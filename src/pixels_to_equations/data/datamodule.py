from typing import Literal

import lightning as L
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import Clips, collate_clips, decode_batch


class VideoData(L.LightningDataModule):
    def __init__(
        self,
        root: str,
        batch_size: int = 128,
        num_workers: int = 4,
        pin_memory: bool = True,
        jpeg_decode: Literal["auto", "cpu"] = "cpu",
        context_frames: int = 1,
        frame_skip: int = 1,
        rollout_steps: int = 5,
        validation_clips: int = 8192,
        seed: int = 0,
    ):
        super().__init__()
        if batch_size < 2:
            raise ValueError("Training with Stein regularization requires at least two clips")
        if rollout_steps < 1:
            raise ValueError("Training requires at least one future target")
        self.save_hyperparameters()

    def setup(self, stage):
        h = self.hparams

        cuda = self.trainer.strategy.root_device.type == "cuda"
        self.packed = cuda and h.jpeg_decode == "auto"

        # Clips counts transitions, including those inside the observed history.
        transitions = self.trainer.lightning_module.predictor_context - 1 + h.rollout_steps

        def clips(split):
            return Clips(
                h.root, split, h.context_frames, h.frame_skip, transitions, packed=self.packed
            )

        self.training = clips("train")
        val = clips("val")
        ids = torch.randperm(len(val), generator=torch.Generator().manual_seed(h.seed))
        self.validation = Subset(val, ids[: h.validation_clips].tolist())

    def loader(self, data, shuffle):
        workers = self.hparams.num_workers
        if shuffle and len(data) < 2:
            raise ValueError("Training requires at least two clips")
        return DataLoader(
            data,
            batch_size=self.hparams.batch_size,
            collate_fn=collate_clips,
            shuffle=shuffle,
            # Keep partial batches except for singletons, which have no Stein neighbors.
            drop_last=shuffle and len(data) % self.hparams.batch_size == 1,
            num_workers=workers,
            persistent_workers=workers > 0,
            multiprocessing_context="spawn" if workers else None,
            pin_memory=self.hparams.pin_memory and torch.cuda.is_available(),
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return decode_batch(batch, device)

    def train_dataloader(self):
        return self.loader(self.training, True)

    def val_dataloader(self):
        return self.loader(self.validation, False)
