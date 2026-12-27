"""DySIB window pairs over the same observed timestamps at every context size."""

import json
from pathlib import Path

import lightning as L
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, Subset


class WindowPairs(Dataset):
    def __init__(self, frames, context, skip, max_context, disjoint):
        if not 1 <= context <= max_context or skip < 1:
            raise ValueError("Invalid context or stride")
        self.frames = frames
        # Allow the longest disjoint pair, even when comparing shorter overlapping pairs.
        self.first = (max_context - 1) * skip
        self.starts = frames.shape[1] - max_context * skip - self.first
        if self.starts < 1:
            raise ValueError("Video too short for the longest window pair")
        past = torch.arange(1 - context, 1) * skip
        self.offsets = torch.stack((past, past + (context if disjoint else 1) * skip))

    def __len__(self):
        return self.frames.shape[0] * self.starts

    def __getitem__(self, index):
        video, start = divmod(index, self.starts)
        return self.frames[video, self.first + start + self.offsets]

    def __getitems__(self, indices):
        ids = torch.as_tensor(indices)
        t = self.first + (ids % self.starts)[:, None, None] + self.offsets
        return self.frames[(ids // self.starts)[:, None, None], t].unbind()


class DySIBData(L.LightningDataModule):
    def __init__(
        self,
        cache: str,
        context_frames: int = 2,
        frame_skip: int = 4,
        max_context_frames: int = 3,
        disjoint: bool = False,
        batch_size: int = 1024,
        validation_batches: int = 8,
        seed: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage):
        h = self.hparams
        cache = Path(h.cache)
        spec = json.loads((cache / "metadata.json").read_text())
        meta = spec["dataset"]
        cfg = meta["config"]
        dim = spec["size"] ** 2 * (3 if spec["mode"] == "RGB" else 1)

        def pairs(split):
            batch = load_file(cache / f"{split}.safetensors")
            ids = [i for i, s in enumerate(meta["splits"]) if s == split]
            video_ids = torch.tensor(ids)[:, None] * cfg["replicas"] + torch.arange(cfg["replicas"])
            frames = batch["pixels"]
            if not torch.equal(batch["video_id"], video_ids.flatten()):
                raise ValueError(f"Incorrect {split} trajectory ids")
            if frames.dtype != torch.uint8 or frames.shape != (
                video_ids.numel(),
                cfg["steps"],
                dim,
            ):
                raise ValueError(f"Incorrect {split} pixel cache")
            return WindowPairs(
                frames, h.context_frames, h.frame_skip, h.max_context_frames, h.disjoint
            )

        self.train = pairs("train")
        val = pairs("val")
        n = h.validation_batches * h.batch_size
        if h.batch_size < 2 or h.batch_size > len(self.train) or not 1 <= n <= len(val):
            raise ValueError("Need complete train and validation contrastive batches")
        ids = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:n]
        self.val = Subset(val, ids.tolist())

    def train_dataloader(self):
        return DataLoader(
            self.train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(self.hparams.seed),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val, batch_size=self.hparams.batch_size, pin_memory=torch.cuda.is_available()
        )
