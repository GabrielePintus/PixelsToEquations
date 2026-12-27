"""Fit and validate direct symbolic maps for the reducers selected by an affine sweep."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import yaml

from pixels_to_equations.discovery.symbolic import fit_frontier, load_windows
from pixels_to_equations.experiments import Experiment, sweep_folder


def selected_runs(selection, reducers):
    """Resolve the actual checkpoint directories without system-specific choices."""
    with selection.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["system"] for row in rows}) != len(rows):
        raise ValueError("Expected one selection per system")
    runs = {}
    for row in rows:
        system = row["system"]
        context, width, seed = (int(row[key]) for key in ("context", "width", "seed"))
        name = f"{system}-ctx{context}-q{width}-seed{seed}"
        paths = list(reducers.glob(f"**/{name}/{row['run']}/config.yaml"))
        if len(paths) != 1:
            raise ValueError(f"Expected one selected config for {name}, found {len(paths)}")
        run = paths[0].parent
        cfg = yaml.safe_load(paths[0].read_text())
        data, model = cfg["data"], cfg["model"]
        if (
            cfg["seed_everything"],
            data["context_frames"],
            model["latent_dim"],
            model["predictor"],
        ) != (seed, context, width, "linear"):
            raise ValueError(f"Selection and checkpoint config disagree for {name}")
        runs[system] = run
    return runs


def search(train, run, folder, seed):
    # Each worker runs serial PySR independently. Only the observed train states are passed.
    frontier = fit_frontier(train, run=run, folder=folder, seed=seed)
    best = frontier.sort_values(["loss", "complexity"]).iloc[0]
    print(
        f"{folder}  MSE {best.loss:.9g}  {best.complexity} nodes  {best.seconds:.1f} s", flush=True
    )


def fit(runs, out, seeds, jobs, train_windows):
    # Use spawn to keep Julia separate from the parent process's PyTorch runtime.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as pool:
        futures = []
        for system, run in runs.items():
            windows = load_windows(run, train_windows=train_windows)[2]
            for seed in seeds:
                folder = out / system / f"direct-{seed}"
                futures.append(pool.submit(search, windows["train"], str(run), folder, seed))
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", nargs="?", type=int, help="ORFEO array ID, omitted for local runs")
    parser.add_argument(
        "--stage",
        choices=("all", "fit", "evaluate", "test"),
        default="all",
        help="all runs fit and validation only. test replays the frozen selection separately.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--train-windows",
        type=int,
        default=4096,
        help="Maximum number of distinct training windows",
    )
    parser.add_argument(
        "--experiment", help="Resolve caches, reducers and results from a YAML file"
    )
    args = parser.parse_args()
    if args.train_windows < 1:
        parser.error("--train-windows must be positive")
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive job count and unique seeds")
    import torch

    torch.set_num_threads(1)
    subfolder = str(args.sweep) if args.sweep is not None else ""
    results = sweep_folder("evaluation", "affine") / subfolder
    reducers = sweep_folder("reduction", "affine") / subfolder
    if args.experiment:
        if args.sweep is not None:
            parser.error("Choose either --experiment or an array ID")
        experiment = Experiment.load(args.experiment)
        results, reducers = experiment.evaluation, experiment.reducers
    runs = selected_runs(results / "selection.csv", reducers)
    if args.experiment:
        if set(runs) != set(experiment.caches):
            raise ValueError("Experiment and selection cover different systems")
        for system, run in runs.items():
            experiment.check_run(system, run)
    out = results / "symbolic"
    if args.stage in ("fit", "all"):
        fit(runs, out, args.seeds, args.jobs, args.train_windows)
    if args.stage in ("evaluate", "all"):
        from pixels_to_equations.discovery.report import evaluate

        evaluate(runs, out, args.seeds, args.train_windows)
    if args.stage == "test":
        from pixels_to_equations.discovery.holdout import evaluate

        evaluate(runs, out)


if __name__ == "__main__":
    main()
