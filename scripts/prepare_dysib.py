"""Cache only train/validation pixels for the DySIB comparison. No simulator states."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
from PIL import Image
from safetensors.numpy import save_file
from tqdm import tqdm


def resize(blob, mode, size):
    with Image.open(BytesIO(blob)) as image:
        pixels = image.convert(mode).resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(pixels, dtype=np.uint8).ravel()


def convert(chunk):
    blobs, mode, size = chunk
    return np.stack([resize(blob, mode, size) for blob in blobs])


def prepare(root, output, mode="L", size=28, workers=4):
    meta = json.loads((root / "metadata.json").read_text())
    cfg = meta["config"]
    steps = cfg["steps"]
    splits = np.repeat(meta["splits"], cfg["replicas"])
    source = lance.dataset(str(root / "frames.lance"), version=meta["frame_version"])
    if source.count_rows() != len(splits) * steps:
        raise ValueError("Frame count disagrees with dataset metadata")
    output.mkdir(parents=True, exist_ok=True)
    spec = {"dataset": meta, "mode": mode, "size": size}
    manifest = output / "metadata.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Cache metadata changed. Use a new output directory.")
    manifest.write_text(json.dumps(spec, indent=2) + "\n")

    # Read a bounded number of trajectories at a time, keeping Lance in the parent.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for split in ("val", "train"):
            dest = output / f"{split}.safetensors"
            if dest.exists():
                continue
            ids = np.flatnonzero(splits == split)
            frames = np.empty((len(ids), steps, size**2 * (3 if mode == "RGB" else 1)), np.uint8)
            for i in tqdm(range(0, len(ids), 32), desc=f"{root.name} {split}"):
                batch = ids[i : i + 32]
                rows = (batch[:, None] * steps + np.arange(steps)).ravel()
                blobs = source.take(rows.tolist(), columns=["image"])["image"].to_pylist()
                jobs = ((blobs[j : j + steps], mode, size) for j in range(0, len(blobs), steps))
                frames[i : i + len(batch)] = np.stack(list(pool.map(convert, jobs)))
            temp = dest.with_suffix(".tmp")
            save_file({"pixels": frames, "video_id": ids}, temp)
            temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=("lotka_volterra", "projectile_motion"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("L", "RGB"), default="L")
    parser.add_argument("--size", type=int, default=28)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    default = Path("outputs/benchmarks/dysib/cache") / args.system / f"{args.mode}{args.size}"
    prepare(
        args.root or Path("data") / args.system,
        args.output or default,
        args.mode,
        args.size,
        args.workers,
    )
