"""Historical direct and distilled comparison on the original MLP sweep."""

import argparse
from pathlib import Path

from pixels_to_equations.discovery.symbolic import HORIZON, SKIP, fit_frontier, load_windows

RUNS = {
    "lotka_volterra": "q2/lotka_volterra-ctx1-q2-seed1/c602e60a04",
    "projectile_motion": "q4/projectile_motion-ctx2-q4-seed0/8fa8384f23",
}
BASE = Path("outputs/reduction/predictive/2191180")
OUTPUT = Path("outputs/evaluation/predictive/2191180/symbolic")


def load_data(system):
    model, data, windows = load_windows(BASE / RUNS[system])
    assert data.hparams.frame_skip == SKIP and data.hparams.eval_horizon == HORIZON
    return model, data, windows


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
