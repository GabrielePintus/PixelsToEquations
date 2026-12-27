"""Export dense sequences without loading predictor weights into the encoder."""

import json
from pathlib import Path

import torch
import yaml
from lightning.pytorch.cli import instantiate_class
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from .artifacts import sha256
from .data.dataset import Clips, collate_clips, decode_batch


@torch.inference_mode()
def extract(
    checkpoint: Path,
    output: Path | None = None,
    root: Path | None = None,
    batch_size=256,
    workers=0,
    device="cpu",
):
    config = yaml.safe_load((checkpoint.parents[1] / "config.yaml").read_text())
    encoder = instantiate_class((), config["model"]["encoder"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict(
        {
            k.removeprefix("encoder."): v
            for k, v in saved["state_dict"].items()
            if k.startswith("encoder.")
        }
    )
    encoder.eval().requires_grad_(False).to(device)
    data = config["data"]
    out = output or checkpoint.parents[1] / "latents" / checkpoint.stem
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "step": saved["global_step"],
        "sha256": sha256(checkpoint),
        "dtype": "bfloat16",
        "context_frames": data["context_frames"],
        "frame_skip": data.get("frame_skip", 1),
        "shapes": {},
        "split_sha256": {},
    }
    for split in ("train", "val", "test"):
        clips = Clips(
            root or data["root"],
            split,
            context_frames=data["context_frames"],
            frame_skip=metadata["frame_skip"],
            rollout_steps=0,
            packed=torch.device(device).type == "cuda" and data.get("jpeg_decode", "cpu") == "auto",
        )
        loader = DataLoader(
            clips,
            batch_size=batch_size,
            collate_fn=collate_clips,
            num_workers=workers,
            pin_memory=data.get("pin_memory", True) and torch.device(device).type == "cuda",
            multiprocessing_context="spawn" if workers else None,
        )
        batches = []
        for frames in tqdm(loader, desc=split):
            z = encoder(decode_batch(frames, device)[:, 0].float() / 255)
            batches.append(z.to("cpu", dtype=torch.bfloat16))
        latents = torch.cat(batches).reshape(len(clips.videos), clips.windows, -1)
        if not torch.isfinite(latents).all():
            raise ValueError(f"Nonfinite {split} latents")
        ids = torch.from_numpy(clips.videos)
        save_file(
            {
                "latents": latents,
                "trajectory_id": ids,
                "family_id": ids // clips.replicas,
                "frame_id": torch.from_numpy(clips.frame_ids),
            },
            out / f"{split}.safetensors",
        )
        metadata["split_sha256"][split] = sha256(out / f"{split}.safetensors")
        metadata["shapes"][split] = list(latents.shape)
        metadata["dataset"] = clips.metadata
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return out
