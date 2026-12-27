"""Independent PySR searches on the two selected predictive representations."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

RUNS = {
    "lotka_volterra": "q2/lotka_volterra-ctx1-q2-seed1/c602e60a04",
    "projectile_motion": "q4/projectile_motion-ctx2-q4-seed0/8fa8384f23",
}
BASE = Path("outputs/reduction/predictive/2191180")
OUTPUT = Path("outputs/evaluation/predictive/2191180/symbolic")
HORIZON, SKIP = 30, 4


def window_indices(videos, length, count=None, *, skip=SKIP, horizon=HORIZON):
    starts = length - skip * horizon
    if min(starts, skip, horizon) < 1:
        raise ValueError("The chosen stride and horizon do not fit the aligned histories")
    ids = np.arange(videos * starts)
    if count is not None:
        ids = np.random.default_rng(42).choice(ids, count, replace=False)
    video, start = np.divmod(ids, starts)
    return video[:, None], start[:, None] + skip * np.arange(horizon + 1)


def load_data(system):
    model, data, windows = load_windows(BASE / RUNS[system])
    assert data.hparams.frame_skip == SKIP and data.hparams.eval_horizon == HORIZON
    return model, data, windows


def load_windows(run, *, test=False):
    """Encode histories on the saved time grid. Only explicit test scoring reads test data."""
    import torch

    from pixels_to_equations.data.latent_pairs import LatentPairs
    from pixels_to_equations.models.reduction import PredictiveAutoencoder

    config = yaml.safe_load((run / "config.yaml").read_text())
    data = LatentPairs(**{**config["data"], "root": None})
    data.setup("test" if test else "fit")
    evaluation = data.windows["test" if test else "val"]
    model = (
        PredictiveAutoencoder.load_from_checkpoint(
            run / "checkpoints/best.ckpt", map_location="cpu", weights_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    windows = {}
    splits = (("test", None),) if test else (("train", 4096), ("val", None))
    for split, count in splits:
        x = data.windows[split].pairs
        q = torch.cat([model(batch) for batch in x.split(128)]).double().numpy()
        idx = window_indices(*q.shape[:2], count, skip=evaluation.skip, horizon=evaluation.horizon)
        windows[split] = q[idx]
    return model, data, windows


def teacher_increments(model, x):
    import torch

    return model.predictor(torch.from_numpy(x).float()).double().numpy()


def affine_fit(x, y):
    return np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0].T


def objective(window, model, method):
    """Return regression inputs, future observations or residual targets, and an affine guess."""
    x = window[:, :-1].reshape(-1, window.shape[-1])
    if method == "direct":
        delta = np.diff(window, axis=1).reshape(x.shape)
        return window[:, 0], window[:, 1:], affine_fit(x, delta)
    if method == "distill":
        delta = teacher_increments(model, x)
        return x, delta[:, None, :], affine_fit(x, delta)
    raise ValueError(method)


def template(width, horizon, method):
    names = [f"q{i}" for i in range(width)]
    functions = [f"d{i}" for i in range(width)]
    args = ", ".join(names)
    expressions = [f"{f}({args})" for f in functions]
    if method == "direct":
        expressions = [f"{q} + {d}" for q, d in zip(names, expressions)]
    columns = names.copy()
    lines = ["err = 0.0"]
    for h in range(1, horizon + 1):
        lines.append(f"({args},) = ({', '.join(expressions)},)")
        for i, q in enumerate(names):
            target = f"target{h}_{i}"
            columns.append(target)
            lines.append(f"err = err + ({q} - {target}) * ({q} - {target})")
    lines.append(f"err / {width * horizon}.0")
    return functions, columns, "\n".join(lines)


def fit_frontier(
    window, *, run, folder, seed, method="direct", model=None, refit=False, cache_only=False
):
    """Fit one joint map or reuse the matching search on these training observations."""
    import pandas as pd

    x, y, affine = objective(window, model, method)
    n, horizon, width = y.shape
    functions, columns, body = template(width, horizon, method)
    guess = {}
    for name, row in zip(functions, affine):
        terms = [f"({float(c)!r} * #{j})" for j, c in enumerate(row[:-1], 1)]
        guess[name] = " + ".join([*terms, f"({float(row[-1])!r})"])
    settings = {
        "elementwise_loss": "L1DistLoss()",  # The template already returns MSE against zero.
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sin", "cos"],
        "niterations": 50,
        "populations": 4,
        "population_size": 30,
        "ncycles_per_iteration": 50,
        "deterministic": True,
        "parallelism": "serial",
        "random_state": seed,
        "precision": 64,
        "temp_equation_file": True,
        "progress": False,
        "verbosity": 0,
        "maxsize": 22 * width,
        "parsimony": 1e-4,
        "guesses": [guess],
        "fraction_replaced_guesses": 0.05,
        "batching": True,
        "batch_size": 256,
    }
    matrix = np.column_stack((x, y.reshape(n, -1)))
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run": run,
        "method": method,
        "settings": settings,
        "combine": body,
        "data_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
    }
    config = folder / "settings.json"
    results = folder / "frontier.csv"
    if results.exists() and not refit:
        if not config.exists() or json.loads(config.read_text()) != metadata:
            raise ValueError(f"Search inputs changed in {folder}. Use a new folder or refit=True.")
        return pd.read_csv(results, float_precision="round_trip")
    if cache_only:
        raise FileNotFoundError(f"Missing search at {results}. Run the fit stage first.")

    from pysr import PySRRegressor, TemplateExpressionSpec

    print(run, method, seed, matrix.shape, "starting", flush=True)
    spec = TemplateExpressionSpec(expressions=functions, variable_names=columns, combine=body)
    reg = PySRRegressor(expression_spec=spec, **settings)
    start = perf_counter()
    reg.fit(matrix, np.zeros(n), variable_names=columns)
    frontier = reg.equations_[["complexity", "loss", "equation"]].copy()
    frontier["seconds"] = perf_counter() - start
    config.write_text(json.dumps(metadata, indent=2))
    frontier.to_csv(results, index=False)
    return frontier


def search(system, method, seed):
    import pysr  # noqa: F401  # Initialize Julia before loading PyTorch.

    model, _, windows = load_data(system)
    frontier = fit_frontier(
        windows["train"],
        run=RUNS[system],
        folder=OUTPUT / system / f"{method}-{seed}",
        seed=seed,
        method=method,
        model=model,
    )
    print(frontier.sort_values("loss").head(1).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=RUNS)
    parser.add_argument("method", choices=("direct", "distill"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    search(args.system, args.method, args.seed)
