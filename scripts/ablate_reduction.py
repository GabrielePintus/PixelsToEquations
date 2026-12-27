"""Launch three paired seeds per predictor configuration, or preview the full grid."""

import argparse
import math
import shlex
from pathlib import Path

import yaml
from sweep_reduction import CASES

CONFIG = Path("configs/reduction/ablation.yaml")
SYSTEMS = [(CASES[0], 2), (CASES[2], 4)]
# Tasks 8 and 9 are separate controls matching the previous 32-unit sweep.
GRID = [(system, ratio) for system in SYSTEMS for ratio in (0, 1, 2, 4)]
CONTROLS = [(system, None) for system in SYSTEMS]


def commands(task, output, decay, predictor_decay, seeds):
    if any(not math.isfinite(wd) or wd < 1e-4 for wd in (decay, predictor_decay)):
        raise ValueError("Ablation weight decay must be finite and at least 1e-4")
    ((system, context, cache), width), ratio = (GRID + CONTROLS)[task]
    hidden = 32 if ratio is None else width * max(1, ratio)
    architecture = "mlp" if ratio != 0 else "linear"
    label = "mlp32" if ratio is None else (f"mlp{ratio}x" if ratio else "affine")
    tag = f"wd{decay:g}"
    if predictor_decay != decay:
        tag += f"-pwd{predictor_decay:g}"
    for seed in seeds:
        name = f"{system}-ctx{context}-q{width}-{label}-{tag}-seed{seed}"
        options = {
            "config": CONFIG,
            "model.predictor": architecture,
            "model.predictor_dim": hidden,
            "model.input_dim": context * 16,
            "model.latent_dim": width,
            "model.weight_decay": decay,
            "model.predictor_weight_decay": predictor_decay,
            "data.cache": f"outputs/{system}/{cache}",
            "data.context_frames": context,
            "seed_everything": seed,
            "data.seed": seed,
            "trainer.default_root_dir": output / name,
            "trainer.logger.init_args.group": system,
            "trainer.logger.init_args.name": f"ablate-{name}",
            "trainer.logger.init_args.tags+": f"[{label},{tag},ctx{context}]",
        }
        yield ["fit", *(arg for k, v in options.items() for arg in ("--" + k, str(v)))]


def main():
    config = yaml.safe_load(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", type=int, choices=range(len(GRID) + len(CONTROLS)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--predictor-weight-decay", type=float)
    parser.add_argument("--output", type=Path, default=Path(config["trainer"]["default_root_dir"]))
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    if args.task is None and not args.dry_run:
        parser.error("Choose a task or preview the grid with --dry-run")
    tasks = range(len(GRID)) if args.task is None else [args.task]
    wd = config["model"]["weight_decay"] if args.weight_decay is None else args.weight_decay
    pred_wd = args.predictor_weight_decay
    if pred_wd is None:
        pred_wd = wd if args.weight_decay is not None else config["model"]["predictor_weight_decay"]
    for task in tasks:
        for command in commands(task, args.output, wd, pred_wd, args.seeds):
            command.extend(extra)
            if args.dry_run:
                print(shlex.join(["python", "scripts/train_reduction.py", *command]))
            else:
                from train_reduction import run_experiment

                run_experiment(command)


if __name__ == "__main__":
    main()
