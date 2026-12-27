import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class JpegBatch:
    """One packed CPU buffer for nvJPEG, plus indices restoring temporal order."""

    payload: torch.Tensor
    sizes: list[int]
    indices: torch.Tensor

    def pin_memory(self):
        return JpegBatch(self.payload.pin_memory(), self.sizes, self.indices.pin_memory())

    def decode(self, device):
        from torchcodec.decoders import decode_jpeg

        images = decode_jpeg(list(self.payload.split(self.sizes)), mode="RGB", device=device)
        rgb = torch.stack(images)
        return rgb[self.indices.to(device, non_blocking=True)].flatten(2, 3)


def collate_clips(batch):
    # Lance reads and packs the entire batch in __getitems__.
    return batch if isinstance(batch, JpegBatch) else torch.stack(batch)


def decode_batch(batch, device):
    if isinstance(batch, JpegBatch):
        return batch.decode(device)
    return batch.to(device, non_blocking=True)


class Clips(Dataset):
    """Read only encoded images. Each item is [rollout+1, 3*context, H, W]."""

    def __init__(self, root, split, context_frames=1, frame_skip=1, rollout_steps=5, packed=False):
        self.root = Path(root)
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        cfg = self.metadata["config"]
        # Legacy JPEG datasets predate the format field. WebP always uses Pillow.
        self.packed = packed and cfg["storage"].get("format", "jpeg") == "jpeg"
        self.steps = cfg["steps"]
        self.replicas = cfg["replicas"]
        self.videos = np.flatnonzero(np.repeat(self.metadata["splits"], self.replicas) == split)
        context_span = (context_frames - 1) * frame_skip
        self.windows = self.steps - context_span - frame_skip * rollout_steps
        if min(context_frames, frame_skip, self.windows, len(self.videos)) < 1 or rollout_steps < 0:
            raise ValueError("Invalid temporal window or empty split")
        self.offsets = (
            np.arange(rollout_steps + 1)[:, None] + np.arange(context_frames)
        ) * frame_skip
        # Each state is timestamped at the end of its input context.
        self.frame_ids = np.arange(self.windows) + context_span
        self.frames = None

    def __len__(self):
        return len(self.videos) * self.windows

    def __getitem__(self, index):
        return self.read_batch([index], packed=False)[0]

    def __getitems__(self, indices):
        return self.read_batch(indices, self.packed)

    def read_batch(self, indices, packed):
        if self.frames is None:
            self.frames = lance.dataset(
                str(self.root / "frames.lance"), version=self.metadata["frame_version"]
            )
        video, start = np.divmod(indices, self.windows)
        base = self.videos[video] * self.steps + start
        rows = base[:, None, None] + self.offsets
        unique, inverse = np.unique(rows.ravel(), return_inverse=True)
        images = self.frames.take(unique.tolist(), columns=["image"])["image"]
        if packed:
            blobs = images.to_pylist()
            payload = torch.frombuffer(bytearray().join(blobs), dtype=torch.uint8)
            return JpegBatch(
                payload, list(map(len, blobs)), torch.from_numpy(inverse.reshape(rows.shape))
            )
        rgb = np.stack([np.asarray(Image.open(BytesIO(img.as_py()))) for img in images])
        decoded = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        clips = decoded[torch.from_numpy(inverse)].reshape(*rows.shape, *decoded.shape[1:])
        return clips.flatten(2, 3).unbind(0)
