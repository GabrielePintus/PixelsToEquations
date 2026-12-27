"""Maintainer utility. Export the verified affine sweep without raw video or run logs."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from verify_reference import replay

from pixels_to_equations.artifacts import sha256, verify
from pixels_to_equations.discovery.holdout import freeze
from pixels_to_equations.discovery.symbolic import load_windows
from pixels_to_equations.experiments import Experiment

REFERENCE = Experiment.load("configs/experiments/reference.yaml")
RESULTS = REFERENCE.evaluation
SYMBOLIC = RESULTS / "symbolic"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def portable_model(root, run, names, system=None):
    """Include only inference weights and model settings, excluding cluster and logger state."""
    target = root / run
    (target / "checkpoints").mkdir(parents=True)
    config = yaml.safe_load((run / "config.yaml").read_text())
    clean = {k: config[k] for k in ("seed_everything", "model", "data")}
    if system:
        clean["data"]["root"] = f"data/{system}"
    (target / "config.yaml").write_text(yaml.safe_dump(clean, sort_keys=False))
    for name in names:
        file = run / f"checkpoints/{name}.ckpt"
        original = torch.load(file, map_location="cpu", weights_only=True)
        keys = (
            "state_dict",
            "hyper_parameters",
            "pytorch-lightning_version",
            "global_step",
            "epoch",
        )
        torch.save({k: original[k] for k in keys}, root / file)


def copy(root, path):
    (root / path).parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(path, root / path)


def compact(dest, maps):
    dest.mkdir(exist_ok=False, parents=True)
    for name in ("scores.csv", "paired.csv", "curves.csv"):
        shutil.copyfile(SYMBOLIC / "test" / name, dest / name)
    for file in (RESULTS / "selection.csv", RESULTS / "dimensions.csv", SYMBOLIC / "selected.json"):
        shutil.copyfile(file, dest / file.name)
    for system, info in maps.items():
        model, data, windows = load_windows(Path(info["run"]), test=True)
        grid = data.windows["test"]
        ids = data.families["test"].reshape(*grid.pairs.shape[:2])[:, : grid.starts].ravel()
        layer = model.predictor[0]
        np.savez_compressed(
            dest / f"{system}.npz",
            states=windows["test"],
            families=ids,
            weight=layer.weight.numpy(),
            bias=layer.bias.numpy(),
        )
    write_json(dest / "sha256.json", {p.name: sha256(p) for p in sorted(dest.iterdir())})
    replay(dest)


def package(root, maps):
    # Explicit file allowlist. Include both sweep checkpoint choices for re-scoring.
    for file in ("selection.csv", "dimensions.csv", "runs.csv"):
        copy(root, RESULTS / file)
    for file in ("selected.json", "scores.csv", "curves.csv", "equations.csv"):
        copy(root, SYMBOLIC / file)
    for file in ("scores.csv", "curves.csv", "paired.csv", "splits.json"):
        copy(root, SYMBOLIC / "test" / file)
    for system, cache_name in REFERENCE.caches.items():
        cache = Path(cache_name)
        run = cache.parents[1]
        meta = json.loads((cache / "metadata.json").read_text())
        verify(run / "checkpoints/last.ckpt", meta["sha256"])
        portable_model(root, run, ["last"], system)
        meta["checkpoint"] = str(run / "checkpoints/last.ckpt")
        meta["sha256"] = sha256(root / meta["checkpoint"])
        meta["split_sha256"] = {}
        for split in ("train", "val", "test"):
            path = cache / f"{split}.safetensors"
            copy(root, path)
            meta["split_sha256"][split] = sha256(path)
        write_json(root / cache / "metadata.json", meta)
        for seed in range(3):
            for file in ("frontier.csv", "settings.json"):
                copy(root, SYMBOLIC / system / f"direct-{seed}" / file)
    configs = sorted(REFERENCE.reducers.glob("q*/*/*/config.yaml"))
    if len(configs) != 144:
        raise ValueError(f"Expected 144 completed reference runs, found {len(configs)}")
    for cfg in configs:
        portable_model(root, cfg.parent, ["best", "last"])
    # The compact checkpoints have different bytes. Retain the source provenance separately.
    source = json.loads((SYMBOLIC / "test/frozen.json").read_text())
    write_json(root / SYMBOLIC / "test/source-hashes.json", source["sha256"])
    source["sha256"] = {name: sha256(root / name) for name in source["sha256"]}
    write_json(root / SYMBOLIC / "test/frozen.json", source)
    for name in (
        "selected.json",
        "selection.csv",
        "dimensions.csv",
        "curves.csv",
        "paired.csv",
        "scores.csv",
    ):
        rel = (
            SYMBOLIC / "test"
            if name in ("scores.csv", "curves.csv", "paired.csv")
            else SYMBOLIC
            if name == "selected.json"
            else RESULTS
        )
        verify(root / rel / name, sha256(Path("reference") / name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact", type=Path, help="Create a new compact numerical reference instead of a ZIP"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    maps = json.loads((SYMBOLIC / "selected.json").read_text())
    freeze({s: Path(m["run"]) for s, m in maps.items()}, SYMBOLIC)
    if args.compact:
        compact(args.compact, maps)
        return
    replay(Path("reference"))
    dest = Path("dist/pixels-to-equations-reference")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        package(Path(work), maps)
        archive = Path(shutil.make_archive(str(dest), "zip", work))
    archive.with_suffix(".zip.sha256").write_text(f"{sha256(archive)}  {archive.name}\n")
    print(archive)


if __name__ == "__main__":
    main()
