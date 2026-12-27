"""Time-aligned histories from a dense, frozen single-frame JEPA cache."""

import hashlib
import json
from pathlib import Path

import lance
import lightning as L
import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from pixels_to_equations.artifacts import same_dataset, verify
from pixels_to_equations.evaluation.diagnostics import physical_states


def pair_frames(z, skip):
    return matched_histories(z, skip, 2)


def matched_histories(z, skip, context_frames, max_context_frames=2):
    """Concatenate oldest to newest, using the same final timestamps across contexts."""
    if z.ndim != 3 or skip < 1 or not 1 <= context_frames <= max_context_frames:
        raise ValueError("Expected [video, frame, feature], positive skip and a valid context")
    start = (max_context_frames - 1) * skip
    length = z.size(1) - start
    if length <= 0:
        raise ValueError("Video too short for the longest context")
    offsets = range(start - (context_frames - 1) * skip, start + 1, skip)
    return torch.cat([z[:, t : t + length] for t in offsets], dim=-1)


class PairWindows(Dataset):
    """Advance the whole history by one stride without crossing video boundaries."""

    def __init__(self, pairs, skip, horizon):
        self.pairs = pairs
        self.skip = skip
        self.horizon = horizon
        self.starts = pairs.size(1) - skip * horizon
        if min(self.starts, skip, horizon) < 1:
            raise ValueError("Need at least horizon * frame_skip + 1 aligned histories per video")

    def __len__(self):
        return len(self.pairs) * self.starts

    def __getitem__(self, index):
        video, start = divmod(index, self.starts)
        return self.pairs[video, start :: self.skip][: self.horizon + 1]


class LatentPairs(L.LightningDataModule):
    def __init__(
        self,
        cache: str,
        root: str | None = None,
        frame_skip: int = 4,
        horizon: int = 16,
        batch_size: int = 512,
        seed: int = 0,
        context_frames: int = 2,
        eval_horizon: int | None = None,
        max_context_frames: int = 2,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage):
        h = self.hparams
        cache = Path(h.cache)
        meta = json.loads((cache / "metadata.json").read_text())
        # A dense single-frame cache supports independent rollout strides.
        if meta["context_frames"] != 1 or h.frame_skip < 1:
            raise ValueError("Expected a single-frame JEPA cache and positive frame_skip")
        checkpoint_name = Path(meta.get("checkpoint", f"{cache.name}.ckpt")).name
        checkpoint = cache.parent.parent / "checkpoints" / checkpoint_name
        if not checkpoint.is_file() and meta.get("checkpoint"):
            checkpoint = Path(meta["checkpoint"])
        if (
            checkpoint.is_file()
            and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != meta["sha256"]
        ):
            raise ValueError("Stale JEPA cache. Re-extract latents for this checkpoint.")
        cfg = meta["dataset"]["config"]
        states = None
        if h.root is not None:
            root = Path(h.root)
            if not same_dataset(meta["dataset"], json.loads((root / "metadata.json").read_text())):
                raise ValueError(
                    "The cached embeddings and probe labels belong to different datasets"
                )
            states = lance.dataset(str(root / "states.lance"))
        self.pairs, self.labels, self.windows, self.families = {}, {}, {}, {}
        self.names = (
            ("x", "y", "vx", "vy")
            if cfg.get("environment") == "projectile_motion"
            else ("prey", "predator")
        )
        # Test scoring uses the training variance and the same aligned evaluation
        # windows as validation. Fitting and selection never open the test cache.
        evaluation = "test" if stage == "test" else "val"
        for split in ("train", evaluation):
            path = cache / f"{split}.safetensors"
            if "split_sha256" in meta:
                verify(path, meta["split_sha256"][split])
            batch = load_file(path)
            z = batch["latents"].float()
            ids = batch["family_id"].numpy()
            expected = np.flatnonzero(np.array(meta["dataset"]["splits"]) == split)
            if not np.array_equal(ids, np.repeat(expected, cfg["replicas"])):
                raise ValueError(f"Incorrect family IDs in {split} cache")
            if list(z.shape) != meta["shapes"][split] or not torch.isfinite(z).all():
                raise ValueError(f"Invalid {split} embeddings")
            if not torch.equal(batch["frame_id"], torch.arange(cfg["steps"])):
                raise ValueError("Expected a dense cache with ordered frame IDs")
            if split == "train":
                self.frame_dim = z.size(-1)
                self.frame_variance = z.var(dim=(0, 1), correction=0).mean().item()
                if self.frame_variance <= 0:
                    raise ValueError("Training frames have zero variance")
            pairs = matched_histories(z, h.frame_skip, h.context_frames, h.max_context_frames)
            self.pairs[split] = pairs.flatten(0, 1)
            horizon = (
                h.eval_horizon if split == evaluation and h.eval_horizon is not None else h.horizon
            )
            self.windows[split] = PairWindows(pairs, h.frame_skip, horizon)
            self.families[split] = np.repeat(ids, pairs.size(1))
            if states is None:
                continue
            # Optional probe labels align with the last observation in the history.
            self.labels[split] = physical_states(
                states,
                cfg["steps"],
                self.families[split],
                np.tile(batch["frame_id"][-pairs.size(1) :].numpy(), len(ids)),
                self.names,
            )

    def train_dataloader(self):
        return DataLoader(
            self.windows["train"],
            batch_size=self.hparams.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.hparams.seed),
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.windows["val"],
            batch_size=self.hparams.batch_size,
            pin_memory=torch.cuda.is_available(),
        )
