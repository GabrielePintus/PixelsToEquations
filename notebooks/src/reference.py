"""Open the archived models and read images without loading simulator labels."""

import json
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
import torch
import yaml
from PIL import Image

from pixels_to_equations.artifacts import same_dataset, verify
from pixels_to_equations.experiments import Experiment
from pixels_to_equations.models.encoders import CNNEncoder
from pixels_to_equations.models.reduction import PredictiveAutoencoder

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Experiment.load(ROOT / "configs/experiments/reference.yaml")
SWEEP = ROOT / REFERENCE.evaluation
SYMBOLIC = SWEEP / "symbolic"
TEST = SYMBOLIC / "test"


def open_video(system):
    data = ROOT / "data" / system
    meta = json.loads((data / "metadata.json").read_text())
    frames = lance.dataset(str(data / "frames.lance"), version=meta["frame_version"])
    return frames, meta


def read_images(frames, rows):
    raw = frames.take(rows.tolist(), columns=["image"])["image"]
    return np.stack([np.asarray(Image.open(BytesIO(img.as_py())).convert("RGB")) for img in raw])


def sample(system, split, count, seed, *, skip=None):
    """Sample one frame per video, or earlier/current/future triples for motion checks."""
    frames, meta = open_video(system)
    assert meta["config"]["replicas"] == 1
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.flatnonzero(np.array(meta["splits"]) == split), count, replace=False)
    steps = meta["config"]["steps"]
    if skip is None:
        return read_images(frames, ids * steps + rng.integers(steps, size=count))
    t = rng.integers(2 * skip, steps - skip, size=count)
    rows = (ids * steps + t)[:, None] + np.array([-skip, 0, skip])
    rgb = read_images(frames, rows.ravel())
    return rgb.reshape(count, 3, *rgb.shape[1:])


def load_encoder(system):
    """Return a frozen, full-precision RGB batch encoder and its sampling metadata."""
    torch.set_num_threads(4)
    if system == "projectile_motion":
        torch.backends.cudnn.allow_tf32 = False
    cache = ROOT / REFERENCE.caches[system]
    run = cache.parents[1]
    record = json.loads((cache / "metadata.json").read_text())
    ckpt = run / "checkpoints/last.ckpt"
    verify(ckpt, record["sha256"])
    meta = json.loads((ROOT / "data" / system / "metadata.json").read_text())
    assert record["context_frames"] == 1 and same_dataset(meta, record["dataset"])
    args = yaml.safe_load((run / "config.yaml").read_text())["model"]["encoder"]["init_args"]
    encoder = CNNEncoder(**args)
    weights = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    encoder.load_state_dict({k[8:]: v for k, v in weights.items() if k.startswith("encoder.")})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder.eval().requires_grad_(False).to(device)

    @torch.no_grad()
    def encode(images):
        x = torch.from_numpy(np.asarray(images)).permute(0, 3, 1, 2)
        return torch.cat([encoder(b.to(device).float() / 255).cpu() for b in x.split(64)])

    print(f"Frozen CNN  ·  {record['step']:,} steps  ·  {device}  ·  112 × 112 RGB → 16")
    return encode, record


def load_reducer(system, *, verify_sweep=False):
    """Check that the chosen reducer belongs to the same frozen JEPA cache."""
    frozen = json.loads((TEST / "frozen.json").read_text())
    info = frozen["systems"][system]
    folder = ROOT / info["run"]
    checkpoint = folder / "checkpoints/best.ckpt"
    paths = [checkpoint, folder / "config.yaml"]
    cache = ROOT / REFERENCE.caches[system]
    if verify_sweep:
        paths.extend(
            [
                SWEEP / "selection.csv",
                SYMBOLIC / "selected.json",
                SYMBOLIC / "scores.csv",
                cache / "metadata.json",
                cache / "train.safetensors",
            ]
        )
    for path in paths:
        verify(path, frozen["sha256"][str(path.relative_to(ROOT))])
    REFERENCE.check_run(system, folder)
    reducer = (
        PredictiveAutoencoder.load_from_checkpoint(
            checkpoint, map_location="cpu", weights_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    return reducer, info
