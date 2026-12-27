"""Launch or preview predictive bottleneck sweeps on frozen JEPA embeddings."""

import argparse
import shlex
from pathlib import Path

from pixels_to_equations.experiments import (
    ORIGINAL,
    SEEDS,
    SWEEPS,
    WIDTHS,
    Experiment,
    cases,
    settings,
    sweep_folder,
)

# Compatibility with the original benchmark and cluster launchers.
CACHES = Experiment.load(
    Path(__file__).resolve().parents[1] / "configs/experiments/reference.yaml"
).caches
CASES = tuple((s, k, CACHES[s]) for s, k in ORIGINAL)


def commands(sweep, width, seeds, output, caches=CACHES):
    for seed in seeds:
        for system, context, cache in cases(sweep, caches):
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
    parser.add_argument(
        "--experiment", type=Path, help="Cache and output paths for an affine sweep"
    )
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    if args.width is None and not args.dry_run:
        parser.error("Choose --width or preview the grid with --dry-run")
    experiment = Experiment.load(args.experiment) if args.experiment else None
    if experiment and (args.sweep != "affine" or args.output):
        parser.error("--experiment requires --sweep affine and supplies the output path")
    output = (
        experiment.reducers if experiment else args.output or sweep_folder("reduction", args.sweep)
    )
    caches = experiment.caches if experiment else CACHES
    for width in WIDTHS if args.width is None else [args.width]:
        for command in commands(args.sweep, width, args.seeds, output, caches):
            command.extend(extra)
            if args.dry_run:
                print(shlex.join(["python", "scripts/train_reduction.py", *command]))
            else:
                from train_reduction import run_experiment

                run_experiment(command)


if __name__ == "__main__":
    main()
