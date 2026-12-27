"""Plan the DySIB conditional sweeps or launch selected experiments locally."""

import argparse
import csv
import gc
import itertools
import math
import shlex
from pathlib import Path

SYSTEMS = ("lotka_volterra", "projectile_motion")


def cells(plan):
    if plan == "diagnostic":
        return [(2, 2), (2, 4)]
    if plan == "grid":
        return list(itertools.product(range(1, 4), range(1, 9)))
    # The paper sweeps each axis with the other fixed at two. Also vary the
    # context at width four to avoid interpreting a too-narrow projectile state.
    widths = range(1, 6 if plan == "pilot" else 9)
    return [(2, m) for m in widths] + [(k, m) for m in (2, 4) for k in (1, 3)]


def commands(args):
    short = args.plan in ("pilot", "diagnostic")
    seeds = args.seeds if args.seeds is not None else ([0] if short else [0, 1, 2])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seeds")
    for seed, (context, width), system in itertools.product(seeds, cells(args.plan), args.systems):
        if args.skip_diagnostic and (context, width) in cells("diagnostic"):
            continue
        options = {
            "config": "configs/benchmarks/dysib.yaml",
            "seed_everything": seed,
            "trainer.default_root_dir": args.output,
            "model.latent_dim": width,
            "data.context_frames": context,
            "data.cache": Path("outputs/benchmarks/dysib/cache") / system / args.pixels,
            "data.disjoint": str(args.disjoint).lower(),
            "trainer.enable_progress_bar": "false",
        }
        if args.standardize:
            options["standardize"] = "true"
        if short:
            options["trainer.max_epochs"] = 6
        yield ["fit", *(x for k, v in options.items() for x in ("--" + k, str(v)))]


def run(command):
    import torch
    import wandb
    from train_dysib import train

    try:
        cli = train(command)
        tr = cli.trainer
        path = Path(tr.checkpoint_callback.dirpath).parent

        saved = torch.load(path / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
        if saved["global_step"] != tr.global_step:
            raise ValueError(f"Stale final checkpoint in {path}")
        mi = float(tr.callback_metrics["val/mi_bits"])
        if not math.isfinite(mi):
            raise ValueError(f"Nonfinite final validation score in {path}")
        metrics = {
            "steps": tr.global_step,
            "final_mi_bits": mi,
            "best_mi_bits": float(tr.checkpoint_callback.best_model_score),
        }
        with (path / "validation.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=metrics)
            writer.writeheader()
            writer.writerow(metrics)
        print(path, metrics, flush=True)
    except BaseException:
        wandb.finish(exit_code=1)
        raise
    wandb.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", choices=("diagnostic", "pilot", "conditional", "grid"), default="pilot"
    )
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument(
        "--skip-diagnostic",
        action="store_true",
        help="Complete the pilot after running its two diagnostic cells",
    )
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--disjoint", action="store_true")
    parser.add_argument("--pixels", default="L28")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", help="Without this flag, print commands only")
    args = parser.parse_args()
    if args.skip_diagnostic and args.plan != "pilot":
        parser.error("--skip-diagnostic only applies to the six-epoch pilot")
    args.output = args.output or Path("outputs/benchmarks/dysib") / args.plan
    for cmd in commands(args):
        if not args.run:
            print(shlex.join(["python", "scripts/train_dysib.py", *cmd]))
        else:
            run(cmd)
            gc.collect()


if __name__ == "__main__":
    main()
