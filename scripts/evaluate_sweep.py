"""Re-score matched validation windows and select a context and width per system."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sweep_reduction import CACHES

from pixels_to_equations.data.latent_pairs import LatentPairs
from pixels_to_equations.evaluation.diagnostics import linear_probe
from pixels_to_equations.evaluation.sufficiency import (
    predictive_context_width,
    predictive_dimension,
    selection_stability,
)
from pixels_to_equations.experiments import (
    CONTEXTS,
    SEEDS,
    SWEEPS,
    WIDTHS,
    Experiment,
    cases,
    settings,
    sweep_folder,
)
from pixels_to_equations.models.reduction import PredictiveAutoencoder


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_paths(root, system, context, sweep="original", caches=CACHES):
    data, model = settings(sweep, system, context, caches[system])
    for width in WIDTHS:
        for seed in SEEDS:
            name = f"{system}-ctx{context}-q{width}-seed{seed}"
            configs = list(root.glob(f"**/{name}/*/config.yaml"))
            if len(configs) != 1:
                raise ValueError(f"Expected one run for {name}, found {len(configs)}")
            cfg = yaml.safe_load(configs[0].read_text())
            # max_context_frames was implicit for the original two-history grid.
            cfg["data"].setdefault("max_context_frames", 2)
            if cfg["seed_everything"] != seed or cfg["data"]["seed"] != seed:
                raise ValueError(f"Mismatched seed for {name}")
            if any(cfg["data"].get(k) != v for k, v in data.items()) or any(
                cfg["model"].get(k) != v for k, v in {**model, "latent_dim": width}.items()
            ):
                raise ValueError(f"Mismatched config for {name}")
            folder = configs[0].parent / "checkpoints"
            last = torch.load(folder / "last.ckpt", map_location="cpu", weights_only=True)
            if last["global_step"] != 5000:
                # The first array used Lightning save_last on a monitored callback,
                # which only refreshed last.ckpt on a new best in this version.
                run_id = folder.parent.name
                summaries = list(root.glob(f"wandb/run-*-{run_id}/files/wandb-summary.json"))
                if (
                    len(summaries) != 1
                    or json.loads(summaries[0].read_text()).get("trainer/global_step") != 4999
                ):
                    raise ValueError(f"No record of 5,000 training steps for {name}")
            yield width, seed, folder / "best.ckpt"


def load_model(path):
    return PredictiveAutoencoder.load_from_checkpoint(
        path, map_location="cpu", weights_only=True
    ).eval()


@torch.inference_mode()
def score(model, data):
    windows = data.windows["val"]
    x = torch.stack([windows[i] for i in range(len(windows))])
    _, decoded = model.decode_rollout(model(x[:, 0]), x.size(1) - 1)
    squared = (decoded - x).square() / data.frame_variance
    new_frames = squared[:, 1:, -data.frame_dim :].mean(-1)
    by_video = new_frames.reshape(-1, windows.starts, new_frames.size(1)).mean(1)
    return by_video.numpy(), squared[:, 0].mean().item()


@torch.inference_mode()
def probe(model, data):
    def encode(split):
        return torch.cat([model(x) for x in data.pairs[split].split(8192)]).numpy().astype(float)

    return linear_probe(
        encode("train"), data.labels["train"], encode("val"), data.labels["val"], data.names
    )


def joint_selection(system, grid, results, tolerance=0.01):
    """Keep the lowest-error seed only after selecting the shape by its seed mean."""
    context, width, stability = predictive_context_width(grid, tolerance)
    case = f"{system}-ctx{context}"
    best = min(
        (r for r in results if r["case"] == case and r["width"] == width),
        key=lambda r: r["nmse"],
    )
    means = grid.mean(axis=(2, 3))
    return {
        "system": system,
        "context": context,
        "width": width,
        "nmse": means[context - 1, width - 1],
        "cutoff": means.min() + tolerance,
        "bootstrap_fraction": stability[context - 1, width - 1],
        "seed": best["seed"],
        "run": best["run"],
    }


def evaluate(root, output, probes, sweep="original", caches=CACHES):
    if (output / "symbolic/test/frozen.json").exists():
        raise ValueError(
            "This selection has already been tested. Choose a new evaluation directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    results, summaries, probe_rows = [], [], []
    grids = {}
    for system, context, cache in cases(sweep, caches):
        case = f"{system}-ctx{context}"
        args, _ = settings(sweep, system, context, cache)
        data = LatentPairs(**args)
        data.setup("fit")
        runs = list(run_paths(root, system, context, sweep, caches))
        errors = []
        for width, seed, path in runs:
            by_video, initial = score(load_model(path), data)
            errors.append(by_video)
            results.append(
                {
                    "case": case,
                    "width": width,
                    "seed": seed,
                    "run": path.parents[1].name,
                    "nmse": by_video.mean(),
                    "initial_nmse": initial,
                    "endpoint_nmse": by_video[:, -1].mean(),
                }
            )
        errors = np.stack(errors).reshape(len(WIDTHS), len(SEEDS), -1, args["eval_horizon"])
        np.save(output / f"{case}.npy", errors)
        grids[system, context] = errors.mean(axis=-1)
        per_seed = errors.mean(axis=(2, 3))
        avg = per_seed.mean(axis=1)
        selected = predictive_dimension(avg)
        stability = selection_stability(errors.mean(axis=-1))
        print(
            case,
            "mean NMSE",
            avg.round(5),
            "selection at 0.005, 0.01, 0.02",
            [predictive_dimension(avg, t) for t in (0.005, 0.01, 0.02)],
        )
        for i in range(len(WIDTHS)):
            summaries.append(
                {
                    "case": case,
                    "width": i + 1,
                    "nmse": avg[i],
                    "seed_sd": per_seed[i].std(ddof=1),
                    "selected": i + 1 == selected,
                    "bootstrap_fraction": stability[i],
                }
            )
    write_csv(output / "runs.csv", results)
    write_csv(output / "dimensions.csv", summaries)
    if sweep != "original":
        selections = []
        for system in caches:
            grid = np.stack([grids[system, k] for k in CONTEXTS])
            selections.append(joint_selection(system, grid, results))
            print("Joint selection", selections[-1])
        write_csv(output / "selection.csv", selections)
    if probes:
        # Only after selection do we open the physical states.
        for system, context, cache in cases(sweep, caches):
            args, _ = settings(sweep, system, context, cache)
            data = LatentPairs(**args, root=f"data/{system}")
            data.setup("fit")
            for width, seed, path in run_paths(root, system, context, sweep, caches):
                for key, value in probe(load_model(path), data).items():
                    probe_rows.append(
                        {
                            "case": f"{system}-ctx{context}",
                            "width": width,
                            "seed": seed,
                            "metric": key,
                            "r2": value,
                        }
                    )
        write_csv(output / "probes.csv", probe_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--sweep", choices=SWEEPS, default="original")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.experiment:
        if args.root or args.sweep != "affine":
            parser.error("--experiment requires --sweep affine and supplies the reducer directory")
        e = Experiment.load(args.experiment)
        evaluate(e.reducers, args.output or e.evaluation, args.probes, args.sweep, e.caches)
    else:
        if not args.root:
            parser.error("Provide a reducer directory or --experiment")
        output = args.output or sweep_folder("evaluation", args.sweep)
        evaluate(args.root, output, args.probes, args.sweep)
