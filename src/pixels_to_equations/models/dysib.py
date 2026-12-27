"""Lightning adapter to the external DySIB reference model at commit 77536c7."""

import hashlib
import importlib.util
import math
from pathlib import Path

import lightning as L
import torch


def reference_model(source):
    path = Path(source) / "models.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the DySIB setup instructions.")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != "ec0d7eeac9d2cb7f8c6ff6f595a3fb2db39bac6332fa12c8033e542afa182132":
        raise ValueError("Unexpected DySIB source. Check out commit 77536c7.")
    spec = importlib.util.spec_from_file_location("dysib_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DYSIB


class DySIB(L.LightningModule):
    def __init__(
        self,
        source: str,
        input_dim: int = 784,
        context_frames: int = 2,
        latent_dim: int = 2,
        lr: float = 1e-4,
        gamma: float = 0.01,
        pixel_mean: float = 0.0,
        pixel_std: float = 1.0,
    ):
        super().__init__()
        if pixel_std <= 0:
            raise ValueError("Constant training pixels")
        self.save_hyperparameters()
        self.network = reference_model(source)(
            input_dim=input_dim, dz=latent_dim, num_frames=context_frames, gamma=gamma
        )

    def normalize(self, frames):
        x = frames.float() / 255
        return (x - self.hparams.pixel_mean) / self.hparams.pixel_std

    def forward(self, frames):
        """Posterior mean for a downstream readout or symbolic fit. Inputs are uint8."""
        return self.network.encoder(self.normalize(frames))[0]

    def _step(self, batch, stage):
        x, y = self.normalize(batch).unbind(dim=1)
        loss, kl, _, mi = self.network(x, y)
        self.log_dict(
            {
                f"{stage}/loss": loss,
                f"{stage}/weighted_kl": kl,
                f"{stage}/mi_bits": mi / math.log(2),
            },
            on_step=stage == "train",
            on_epoch=True,
            batch_size=len(x),
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        # Common posterior noise across validation passes, independent of training RNG.
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            generator = (
                torch.cuda.default_generators[self.device.index]
                if devices
                else torch.default_generator
            )
            generator.manual_seed(12400 + batch_idx)
            return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
