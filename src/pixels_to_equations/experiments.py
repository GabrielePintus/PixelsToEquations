"""Paths and shared data/model settings for matched reduction experiments."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Experiment:
    caches: dict[str, str]
    reducers: Path
    evaluation: Path

    @classmethod
    def load(cls, path):
        cfg = yaml.safe_load(Path(path).read_text())
        caches = cfg["caches"]
        if not caches or any(not isinstance(p, str) or not p for p in caches.values()):
            raise ValueError("Provide a dense cache path for each system")
        return cls(caches, Path(cfg["reducers"]), Path(cfg["evaluation"]))

    def check_run(self, system, run):
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        if cfg["data"]["cache"] != self.caches[system]:
            raise ValueError(f"Selected cache disagrees with experiment for {system}")


ORIGINAL = (("lotka_volterra", 1), ("lotka_volterra", 2), ("projectile_motion", 2))
SWEEPS = ("original", "affine", "mlp")
WIDTHS = range(1, 9)
SEEDS = (0, 1, 2)
CONTEXTS = (1, 2, 3)


def cases(sweep, caches):
    if sweep == "original":
        return ((s, k, caches[s]) for s, k in ORIGINAL)
    return tuple((s, k, cache) for s, cache in caches.items() for k in CONTEXTS)


def sweep_folder(stage, sweep):
    root = Path("outputs") / stage
    return root / "predictive" if sweep == "original" else root / "unified" / sweep


def settings(sweep, system, context, cache):
    """Shared Lightning options for training and checkpoint evaluation."""
    data = {
        "cache": str(cache),
        "context_frames": context,
        "max_context_frames": 2 if sweep == "original" else max(CONTEXTS),
        "frame_skip": 4,
        "horizon": 16,
        "eval_horizon": 30 if sweep == "original" else 29,
    }
    model = {"input_dim": context * 16, "encoder": "mlp", "predictor": "mlp"}
    if sweep != "original":
        model.update(
            predictor="linear" if sweep == "affine" else "mlp",
            weight_decay=1e-4,
            predictor_weight_decay=1e-4,
        )
    return data, model
