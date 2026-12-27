"""Post-training compression of observed JEPA histories with autonomous rollouts."""

import itertools
from typing import Literal

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F


def network(widths):
    layers = []
    for a, b in itertools.pairwise(widths):
        if layers:
            layers.append(nn.SiLU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


def whitening_loss(q):
    flat = q.flatten(0, 1).float()
    mean = flat.mean(0)
    centered = flat - mean
    cov = centered.T @ centered / len(flat)
    identity = torch.eye(cov.size(0), device=q.device)
    return mean.square().mean() + (cov - identity).square().sum() / cov.size(0)


class PredictiveAutoencoder(L.LightningModule):
    def __init__(
        self,
        encoder: Literal["linear", "mlp"] = "linear",
        predictor: Literal["linear", "mlp"] = "linear",
        input_dim: int = 32,
        latent_dim: int = 4,
        hidden_dim: int = 64,
        predictor_dim: int = 32,
        whiten_input: bool = True,
        reconstruction_weight: float = 1.0,
        prediction_weight: float = 1.0,
        future_weight: float | None = None,
        whitening_weight: float = 1.0,
        lr: float = 0.001,
        weight_decay: float = 0.0,
        predictor_weight_decay: float | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        if not 1 <= latent_dim <= input_dim:
            raise ValueError("Expected 1 <= latent_dim <= input_dim")
        self.register_buffer("center", torch.zeros(input_dim))
        self.register_buffer("transform", torch.eye(input_dim))
        enc = [hidden_dim, hidden_dim] if encoder == "mlp" else []
        pred = [predictor_dim] if predictor == "mlp" else []
        self.encoder = network([input_dim, *enc, latent_dim])
        self.decoder = network([latent_dim, hidden_dim, hidden_dim, input_dim])
        self.predictor = network([latent_dim, *pred, latent_dim])
        # Both maps start close to identity. A linear residual plus identity is affine.
        nn.init.normal_(self.predictor[-1].weight, std=0.001)
        nn.init.zeros_(self.predictor[-1].bias)

    def on_fit_start(self):
        train = self.trainer.datamodule.pairs["train"]
        if train.size(1) != self.hparams.input_dim:
            raise ValueError(f"Expected input_dim={train.size(1)} for these histories")
        if self.hparams.whiten_input:
            self.fit_transform(train)

    @torch.no_grad()
    def fit_transform(self, train):
        # Keep all directions. Only the encoder input changes basis, never the MSE targets.
        x = train.double()
        center = x.mean(0)
        eig, basis = torch.linalg.eigh(torch.cov(x.T, correction=0))
        self.center.copy_(center)
        self.transform.copy_(basis / eig.clamp_min(1e-6).sqrt())

    def forward(self, pairs):
        return self.encoder((pairs - self.center) @ self.transform)

    def rollout(self, q, steps):
        future = []
        for _ in range(steps):
            q = q + self.predictor(q)
            future.append(q)
        return torch.stack(future, dim=1)

    def decode_rollout(self, initial, steps):
        """Decode the initial state and its autonomous predictions together."""
        predicted = self.rollout(initial, steps)
        return predicted, self.decoder(torch.cat((initial[:, None], predicted), dim=1))

    def losses(self, pairs, *, frame_dim=None):
        h = self.hparams
        q = self(pairs)
        pred, decoded = self.decode_rollout(q[:, 0], pairs.size(1) - 1)
        forecast = decoded[:, 1:]
        reconstruction = F.mse_loss(decoded, pairs)
        prediction = F.mse_loss(pred, q[:, 1:])
        future = F.mse_loss(forecast, pairs[:, 1:])
        whitening = whitening_loss(q)
        # Older configs explicitly weighted direct reconstruction at every observed time.
        if h.future_weight is not None:
            reconstruction = F.mse_loss(self.decoder(q), pairs)
        loss = (
            h.reconstruction_weight * reconstruction
            + h.prediction_weight * prediction
            + h.whitening_weight * whitening
        )
        if h.future_weight is not None:
            loss = loss + h.future_weight * future
        metrics = {
            "loss": loss,
            "reconstruction_mse": reconstruction,
            "prediction_mse": prediction,
            "future_mse": future,
            "endpoint_mse": F.mse_loss(forecast[:, -1], pairs[:, -1]),
            "whitening": whitening,
        }
        if frame_dim is not None:
            metrics["forecast_mse"] = F.mse_loss(
                forecast[..., -frame_dim:], pairs[:, 1:, -frame_dim:]
            )
        return metrics

    def training_step(self, batch, batch_idx):
        metrics = self.losses(batch)
        self.log_dict({f"train/{key}": val for key, val in metrics.items()})
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        data = self.trainer.datamodule
        metrics = self.losses(batch, frame_dim=data.frame_dim)
        metrics["forecast_nmse"] = metrics["forecast_mse"] / data.frame_variance
        self.log_dict({f"val/{key}": val for key, val in metrics.items()}, on_epoch=True)

    def configure_optimizers(self):
        h = self.hparams
        if h.predictor_weight_decay is None:
            return torch.optim.AdamW(self.parameters(), lr=h.lr, weight_decay=h.weight_decay)
        groups = [
            {"params": itertools.chain(self.encoder.parameters(), self.decoder.parameters())},
            {"params": self.predictor.parameters(), "weight_decay": h.predictor_weight_decay},
        ]
        return torch.optim.AdamW(groups, lr=h.lr, weight_decay=h.weight_decay)
