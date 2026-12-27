"""Representation diagnostics computed without updating the encoder."""

from itertools import batched

import lance
import lightning as L
import numpy as np
import torch
from scipy.spatial import cKDTree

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


def twonn_dimension(x, families, *, distinct_families=False):
    """Estimate dimension from Euclidean distances outside the query family.

    With distinct_families, also exclude the first neighbor's entire family
    when finding the second neighbor. Replicas share a family identifier.
    """
    families = np.asarray(families)
    if families.shape != (len(x),):
        raise ValueError("Expected one family ID per point")
    if len(x) < 3 or len(np.unique(families)) < (3 if distinct_families else 2):
        return None

    # Request progressively more candidates only for queries still missing
    # a neighbor. A fixed k can miss entire trajectories in dense videos.
    tree = cKDTree(x)
    first, second = np.empty((2, len(x)))
    pending = np.arange(len(x))
    k = min(8, len(x))
    while len(pending):
        block_size = max(1, 1_000_000 // k)
        for start in range(0, len(pending), block_size):
            ids = pending[start : start + block_size]
            distances, indices = tree.query(tree.data[ids], k=k)
            groups = families[indices]
            distances[groups == families[ids, None]] = np.inf
            rows = np.arange(len(ids))
            nearest = distances.argmin(axis=1)
            first[ids] = distances[rows, nearest]
            if distinct_families:
                distances[groups == groups[rows, nearest, None]] = np.inf
            else:
                distances[rows, nearest] = np.inf
            second[ids] = distances.min(axis=1)
        if k == len(x):
            break
        pending = pending[~np.isfinite(second[pending])]
        k = min(2 * k, len(x))

    valid = (first > 0) & (second > first) & np.isfinite(second)
    return float(1 / np.log(second[valid] / first[valid]).mean()) if valid.any() else None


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
    history = model.predictor_context
    clips = Clips(
        h.root,
        split,
        context_frames=h.context_frames,
        frame_skip=h.frame_skip,
        rollout_steps=history - 1,
        packed=model.device.type == "cuda" and h.jpeg_decode == "auto",
    )
    rng = np.random.default_rng(h.seed)
    ids = np.sort(rng.choice(len(clips), min(count, len(clips)), replace=False))
    video, start = np.divmod(ids, clips.windows)
    families = clips.videos[video] // clips.replicas
    frames = clips.frame_ids[start] + (history - 1) * h.frame_skip
    features = []
    for batch in batched(ids, h.batch_size):
        images = decode_batch(collate_clips(clips.__getitems__(batch)), model.device)
        z = model.encoder(images.flatten(0, 1).float() / 255).reshape(len(batch), history, -1)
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
            dim = twonn_dimension(val[:, -1], families)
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
                metrics.update(linear_probe(train[:, -1], train_y, val[:, -1], val_y, names))
                if pl_module.predictor_context > 1:
                    scores = linear_probe(
                        train.reshape(len(train), -1),
                        train_y,
                        val.reshape(len(val), -1),
                        val_y,
                        names,
                    )
                    metrics.update({f"history_{key}": score for key, score in scores.items()})
        if metrics:
            pl_module.log_dict(metrics, rank_zero_only=True)
