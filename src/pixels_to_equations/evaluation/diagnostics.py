"""Representation diagnostics computed without updating the encoder."""

from itertools import batched

import lance
import lightning as L
import numpy as np
import torch
from scipy.spatial.distance import cdist

from pixels_to_equations.data.dataset import Clips, collate_clips, decode_batch


def spectrum_metrics(eigen):
    """Numerical rank uses the standard relative tolerance for a square matrix."""
    p = eigen / eigen.sum().clamp_min(1e-12)
    tol = eigen.max() * len(eigen) * torch.finfo(eigen.dtype).eps
    return {
        "latent/covariance_rank": (eigen > tol).sum().float(),
        "latent/effective_rank": (-torch.special.xlogy(p, p).sum()).exp(),
        "latent/participation_ratio": p.square().sum().reciprocal(),
    }


def twonn_dimension(x, families):
    """Exclude the query's entire physical family, including alternate renderings."""
    if len(x) < 3 or len(np.unique(families)) < 2:
        return None
    ratios = []
    for start in range(0, len(x), 256):
        block = slice(start, start + 256)
        distances = cdist(x[block], x)
        distances[families[block, None] == families[None, :]] = np.inf
        distances.partition(1, axis=1)
        first, second = distances[:, :2].T
        valid = (first > 0) & (second > first) & np.isfinite(second)
        ratios.extend(np.log(second[valid] / first[valid]))
    return float(1 / np.mean(ratios)) if ratios else None


def linear_probe(train_x, train_y, val_x, val_y, names=("prey", "predator")):
    """Fit affine least squares on training data and report per-coordinate validation R²."""
    center = train_x.mean(0)
    intercept = train_y.mean(0)
    coef = np.linalg.lstsq(train_x - center, train_y - intercept, rcond=None)[0]
    pred = (val_x - center) @ coef + intercept
    residual = ((val_y - pred) ** 2).sum(0)
    total = ((val_y - val_y.mean(0)) ** 2).sum(0)
    scores = {
        f"probe/{name}_r2": float(1 - residual[i] / total[i])
        for i, name in enumerate(names)
        if total[i] > 0
    }
    if len(scores) == len(names):
        scores["probe/mean_r2"] = sum(scores.values()) / len(names)
    return scores


def sample_latents(model, h, split, count):
    clips = Clips(
        h.root,
        split,
        context_frames=h.context_frames,
        rollout_steps=0,
        packed=model.device.type == "cuda" and h.jpeg_decode == "auto",
    )
    rng = np.random.default_rng(h.seed)
    ids = np.sort(rng.choice(len(clips), min(count, len(clips)), replace=False))
    video, start = np.divmod(ids, clips.windows)
    families = clips.videos[video] // clips.replicas
    frames = start + h.context_frames - 1
    features = []
    for batch in batched(ids, h.batch_size):
        images = decode_batch(collate_clips(clips.__getitems__(batch)), model.device)[:, 0]
        z = model.encoder(images.float() / 255)
        features.append(z.cpu().numpy())
    return np.concatenate(features).astype(np.float64), families, frames


def physical_states(states, steps, families, frames, names):
    # Multiple renderings share the same state row.
    rows, inverse = np.unique(families * steps + frames, return_inverse=True)
    table = states.take(rows.tolist(), columns=names)
    return np.column_stack([column.to_numpy() for column in table.columns])[inverse]


class RepresentationDiagnostics(L.Callback):
    def __init__(self, train_samples: int = 4096, val_samples: int = 2048, probe: bool = True):
        if min(train_samples, val_samples) < 1:
            raise ValueError("Diagnostic sample counts must be positive")
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.probe = probe

    @torch.inference_mode()
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        data = trainer.datamodule
        h = data.hparams
        metrics = {}
        with torch.autocast(pl_module.device.type, enabled=False):
            val, families, frames = sample_latents(pl_module, h, "val", self.val_samples)
            dim = twonn_dimension(val, families)
            if dim is not None:
                metrics["latent/twonn_dimension"] = dim
            if self.probe:
                train, train_families, train_frames = sample_latents(
                    pl_module, h, "train", self.train_samples
                )
                states = lance.dataset(str(data.training.root / "states.lance"))
                steps = data.training.steps
                names = [
                    name for name in states.schema.names if name not in ("family_id", "frame_id")
                ]
                train_y = physical_states(states, steps, train_families, train_frames, names)
                val_y = physical_states(states, steps, families, frames, names)
                metrics.update(linear_probe(train, train_y, val, val_y, names))
        if metrics:
            pl_module.log_dict(metrics, rank_zero_only=True)
