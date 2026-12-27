"""Reproduce the two training losses, then compare autonomous validation forecasts."""

import argparse
import re
from itertools import chain

import numpy as np
import pandas as pd
import sympy as sp
import torch
from compare_symbolic import (
    HORIZON,
    OUTPUT,
    RUNS,
    SKIP,
    load_data,
    objective,
    teacher_increments,
    window_indices,
)


def parse_increments(equation, width):
    """PySR template variables #1,...,#M refer to the current predicted state."""
    names = [f"q{i}" for i in range(width)]
    parts = dict(s.strip().split(" = ", 1) for s in equation.split(";"))
    expr = [
        sp.sympify(re.sub(r"#(\d+)", lambda m: names[int(m[1]) - 1], parts[f"d{i}"]))
        for i in range(width)
    ]
    fn = sp.lambdify(sp.symbols(names), expr, modules="numpy")

    def increments(q):
        return np.column_stack([np.broadcast_to(z, len(q)) for z in fn(*q.T)])

    return expr, increments


def rollout(delta, initial, horizon=HORIZON):
    q = initial
    values = []
    for _ in range(horizon):
        q = q + delta(q)
        values.append(q)
    return np.stack(values, axis=1)


def validated_map(row, method, x, target):
    expr, delta = parse_increments(row.equation, x.shape[-1])
    fitted = rollout(delta, x, target.shape[1]) if method == "direct" else delta(x)[:, None]
    np.testing.assert_allclose(np.mean((fitted - target) ** 2), row.loss, rtol=2e-5, atol=1e-12)
    return expr, delta


def metrics(forecast, observed, frames, model, variance):
    # Equal weight for each coordinate, as in the two original notebooks.
    residual = ((forecast - observed) ** 2).mean(axis=0)
    r2 = (1 - residual / observed.var(axis=0)).mean(axis=-1)
    decoded = model.decoder(torch.from_numpy(forecast).float()).numpy()[..., -frames.shape[-1] :]
    nmse = ((decoded - frames) ** 2).mean(axis=(0, 2)) / variance
    return r2, nmse


def evaluate(system, seeds, baselines=False):
    model, data, windows = load_data(system)
    train, val = windows["train"], windows["val"]
    histories = data.windows["val"].pairs.numpy()
    frames = histories[window_indices(*histories.shape[:2])][:, 1:, -data.frame_dim :]
    rows, curves, formulas = [], [], []
    current = val[:, :-1].reshape(-1, val.shape[-1])
    teacher = teacher_increments(model, current)

    def record(label, delta, seed=None, winner=None):
        forecast = rollout(delta, val[:, 0])
        r2, nmse = metrics(forecast, val[:, 1:], frames, model, data.frame_variance)
        ident = {"system": system, "model": label, "seed": seed}
        rows.append(
            {
                **ident,
                "nodes": None if winner is None else winner.complexity,
                "seconds": None if winner is None else winner.seconds,
                "r2_4": r2[0],
                "r2_64": r2[15],
                "r2_120": r2[-1],
                "mean_r2": r2.mean(),
                "forecast_nmse": nmse.mean(),
                "teacher_mse": np.mean((delta(current) - teacher) ** 2),
            }
        )
        for i in range(HORIZON):
            curves.append({**ident, "frames": SKIP * (i + 1), "r2": r2[i], "nmse": nmse[i]})

    record("MLP", lambda q: teacher_increments(model, q))
    for method in ("direct", "distill"):
        x, target, affine = objective(train, model, method)
        record("Affine " + method, lambda q, a=affine: q @ a[:, :-1].T + a[:, -1])
        if baselines:
            continue
        for seed in seeds:
            file = OUTPUT / system / f"{method}-{seed}" / "frontier.csv"
            frontier = pd.read_csv(file)
            winner = frontier.sort_values(["loss", "complexity"]).iloc[0]
            expr, delta = validated_map(winner, method, x, target)
            record(method, delta, seed, winner)
            formulas.append(
                {
                    "system": system,
                    "model": method,
                    "seed": seed,
                    "nodes": winner.complexity,
                    "loss": winner.loss,
                    "increments": winner.equation,
                    **{f"q{i}(t+4)": str(sp.Symbol(f"q{i}") + e) for i, e in enumerate(expr)},
                }
            )
    return rows, curves, formulas


def plot(curves):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(11, 6.7))
    styles = [
        ("Affine direct", "Affine fit to observations", "#8393a2", ":"),
        ("MLP", "MLP predictor", "#233851", "--"),
        ("direct", "A · Direct", "#007f80", "-"),
        ("distill", "B · Distillation", "#c55220", "-"),
    ]
    for col, (system, title) in enumerate(
        zip(RUNS, ["Lotka–Volterra  ·  1 frame", "Projectile motion  ·  2 frames"])
    ):
        for row, key in enumerate(["r2", "nmse"]):
            ax = axes[row, col]
            for label, name, color, ls in styles:
                data = curves[(curves.system == system) & (curves.model == label)]
                stats = data.groupby("frames")[key].agg(["min", "mean", "max"])
                ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.13, color=color)
                ax.plot(stats.index, stats["mean"], label=name, color=color, ls=ls, lw=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.22)
            ax.set(xlim=(4, 120), xticks=[4, 20, 40, 60, 80, 100, 120])
            if row:
                ax.set(yscale="log", xlabel="Frames ahead", ylabel="Decoded frame NMSE")
            else:
                ax.set(title=title, ylabel="Reduced state R²")
                ax.tick_params(labelbottom=False)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False
    )
    fig.savefig(OUTPUT / "validation.png", dpi=170)
    plt.close(fig)


def report(scores, equations):
    """Keep full precision in the CSV and round only the human-readable equations."""
    lines = [
        "# Symbolic forecasts from predictive embeddings",
        "",
        (
            "Each model starts from the same 1,500 validation histories across 375 videos. "
            "One update advances four frames. The lines show seed means and the bands "
            "span the observed range across PySR seeds. Each system uses a single frozen reducer."
        ),
        "",
        "![Validation rollouts](validation.png)",
        "",
        (
            "R² averages the reduced coordinates. Forecast NMSE measures the newest decoded "
            "frame embedding over all 30 steps. Lower NMSE is better. Teacher MSE compares "
            "the increments predicted on observed validation states with the MLP increments."
        ),
    ]
    for system, title in zip(
        RUNS, ["Lotka–Volterra · one frame", "Projectile motion · two frames"]
    ):
        subset = scores[scores.system == system].drop(columns="system").copy()
        subset = subset.rename(columns={"r2_120": "R² at 120", "mean_r2": "Mean R²"})
        for key in ("seed", "nodes", "seconds"):
            subset[key] = subset[key].map(lambda v: "—" if pd.isna(v) else f"{v:.0f}")
        table = subset.to_markdown(index=False, floatfmt=".5f")
        lines.extend(["", f"## {title}", "", table, ""])
        lines.append(
            "The baselines have no search seed or expression size. "
            "A fits observed rollouts. B distills the MLP increments. "
            "Each seed uses the expression with the lowest loss for its own training objective. "
            "Coefficients below are rounded for display."
        )
        for row in equations[equations.system == system].itertuples():
            width = len(row.increments.split(";"))
            expr, _ = parse_increments(row.increments, width)
            method = "A · Direct" if row.model == "direct" else "B · Distillation"
            lines.extend(["", f"### {method} · seed {row.seed} · {row.nodes} nodes", ""])
            for i, inc in enumerate(expr):
                update = sp.Symbol(f"q{i}") + inc
                rounded = update.xreplace({c: c.evalf(5) for c in update.atoms(sp.Float)})
                rhs = sp.latex(rounded, min=-2, max=3)
                lines.extend([f"$$q_{{{i}}}(t+4) = {rhs}$$", ""])
    (OUTPUT / "comparison.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    outputs = [evaluate(system, args.seeds, args.baselines) for system in RUNS]
    scores, curves, equations = [
        pd.DataFrame(chain.from_iterable(tables)) for tables in zip(*outputs)
    ]
    print(scores.to_string(index=False))
    if args.baselines:
        return
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    curves.to_csv(OUTPUT / "curves.csv", index=False)
    equations.to_csv(OUTPUT / "equations.csv", index=False)
    plot(curves)
    report(scores, equations)


if __name__ == "__main__":
    main()
