"""Launch or preview predictive bottleneck sweeps on frozen JEPA embeddings."""

import argparse
import shlex
from pathlib import Path

CACHES = {
    "lotka_volterra": "1250ecacb6/latents/webp_last",
    "projectile_motion": "9f27fc980e/latents/last",
}
# Preserve the original sweep and the ablations that index its three conditions.
CASES = (
    ("lotka_volterra", 1, CACHES["lotka_volterra"]),
    ("lotka_volterra", 2, CACHES["lotka_volterra"]),
    ("projectile_motion", 2, CACHES["projectile_motion"]),
)
SWEEPS = ("original", "affine", "mlp")
WIDTHS = range(1, 9)
SEEDS = (0, 1, 2)
CONTEXTS = (1, 2, 3)


def cases(sweep):
    if sweep == "original":
        return CASES
    return tuple((s, k, cache) for s, cache in CACHES.items() for k in CONTEXTS)


def sweep_folder(stage, sweep):
    root = Path("outputs") / stage
    return root / "predictive" if sweep == "original" else root / "unified" / sweep


def settings(sweep, system, context, cache):
    """Shared Lightning options for training and checkpoint evaluation."""
    data = {
        "cache": f"outputs/{system}/{cache}",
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


def commands(sweep, width, seeds, output):
    for seed in seeds:
        for system, context, cache in cases(sweep):
            data, model = settings(sweep, system, context, cache)
            name = f"{system}-ctx{context}-q{width}-seed{seed}"
            label = "predictive" if sweep == "original" else f"unified-{sweep}"
            options = {
                "config": "configs/reduction/predictive.yaml",
                "model.latent_dim": width,
                **{f"model.{k}": v for k, v in model.items()},
                **{f"data.{k}": v for k, v in data.items()},
                "seed_everything": seed,
                "data.seed": seed,
                "trainer.default_root_dir": output / name,
                "trainer.logger.init_args.group": system,
                "trainer.logger.init_args.name": f"{label}-{name}",
                "trainer.logger.init_args.tags+": f"[{label},ctx{context}]",
            }
            yield ["fit", *(arg for k, v in options.items() for arg in ("--" + k, str(v)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sweep", choices=SWEEPS, default="original")
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    if args.width is None and not args.dry_run:
        parser.error("Choose --width or preview the grid with --dry-run")
    output = args.output or sweep_folder("reduction", args.sweep)
    for width in WIDTHS if args.width is None else [args.width]:
        for command in commands(args.sweep, width, args.seeds, output):
            command.extend(extra)
            if args.dry_run:
                print(shlex.join(["python", "scripts/train_reduction.py", *command]))
            else:
                from train_reduction import run_experiment

                run_experiment(command)


if __name__ == "__main__":
    main()
