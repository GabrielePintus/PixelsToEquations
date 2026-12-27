"""Reproduce the two-system poster panels from the frozen affine sweep."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from compare_symbolic import load_windows
from evaluate_holdout import freeze, transformed_forecast
from evaluate_symbolic import parse_increments, rollout
from matplotlib.lines import Line2D
from report_discovery import title_for

INK, TEAL, ORANGE, BLUE = "#173449", "#00817e", "#d55722", "#5267b0"
STYLE = {
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.titlepad": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9db4be",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#435d70",
    "ytick.color": "#435d70",
    "axes.axisbelow": True,
    "grid.color": "#dee8ed",
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def selection_panel(ax, dimensions, choice):
    for context, color, marker in [(1, TEAL, "o"), (2, ORANGE, "s"), (3, BLUE, "^")]:
        rows = dimensions[dimensions.case == f"{choice.name}-ctx{context}"].sort_values("width")
        ax.plot(
            rows.width,
            rows.nmse,
            label=f"{context} frame" + ("s" if context > 1 else ""),
            marker=marker,
            lw=2.3,
            color=color,
            ms=6,
        )
    ax.axhline(choice.cutoff, ls="--", color=INK, lw=1.5, label="Eligibility cutoff")
    ax.scatter(
        choice.width, choice.nmse, s=240, fc="none", ec=INK, lw=2, zorder=5, label="Selected"
    )
    ax.set(yscale="log", xlabel="Reduced dimension", ylabel="Validation NMSE", xticks=rows.width)
    ax.grid(axis="y")
    ax.margins(y=0.16)


def forecast_panel(ax, curves, metric):
    for model, label, color, style in [
        ("Affine predictor", "Affine predictor", ORANGE, "--"),
        ("Direct PySR", "Symbolic equations", TEAL, "-"),
    ]:
        df = curves[curves.model == model].sort_values("frames")
        ax.plot(df.frames, df[metric], color=color, lw=2.6, ls=style, label=label)
    ticks = df.frames.to_numpy()[np.linspace(0, len(df) - 1, 6).round().astype(int)]
    ax.set(
        xticks=ticks,
        xlabel="Frames ahead",
        ylabel="Reduced state  ·  R²" if metric == "r2" else "JEPA embedding  ·  NMSE",
    )
    ax.ticklabel_format(useOffset=False, axis="y")
    ax.grid(axis="y")
    ax.margins(x=0.015, y=0.12)


def projection(q, info):
    if info["centered"]:
        return q - info["centered"]["center"]
    modal = info["modal"]
    coords = q @ np.array(modal["coordinate_matrix"]).T + modal["offset"]
    return coords[..., ::2]


def trajectory_panel(ax, observed, predicted, info, starts):
    """Choose one start per video, ordered by observed spread alone."""
    actual = projection(observed[::starts], info)
    paths = projection(predicted[::starts], info)
    spread = np.linalg.norm(actual.std(axis=1), axis=1)
    ids = spread.argsort()[np.rint(np.array([0.1, 0.5, 0.9]) * (len(spread) - 1)).astype(int)]
    for i, color in zip(ids, [BLUE, TEAL, ORANGE]):
        ax.plot(*actual[i].T, "o", ms=5, mfc="white", mec=color, mew=1.4)
        line = np.vstack([actual[i, 0], paths[i]])
        ax.plot(*line.T, color=color, lw=2, zorder=1)
        ax.scatter(*line[0], marker="D", s=58, c=color, edgecolors="white", zorder=3)
    if info["centered"]:
        ax.set(xlabel="$u_0$", ylabel="$u_1$", aspect="equal")
    else:
        ax.set(xlabel="$r_1$", ylabel="$r_2$")
    ax.grid()
    ax.margins(0.1)


def equations(info):
    """Display three significant figures while retaining the saved precision for forecasts."""

    def tex(expr):
        x = sp.sympify(expr)
        return sp.latex(x.xreplace({c: c.evalf(3) for c in x.atoms(sp.Float)}), min=-2, max=3)

    if info["centered"]:
        return [rf"$u_{i}' = {tex(e)}$" for i, e in enumerate(info["centered"]["updates"])]
    return [
        rf"$r_{i}' = r_{i}+v_{i},\quad v_{i}' = {tex(v)}$"
        for i, (_, v) in enumerate(info["modal"]["updates"], 1)
    ]


def save(fig, path):
    for extension in (".pdf", ".png"):
        fig.savefig(path.with_suffix(extension), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render(base):
    symbolic = base / "symbolic"
    maps = json.loads((symbolic / "test/frozen.json").read_text())["systems"]
    freeze({system: Path(info["run"]) for system, info in maps.items()}, symbolic)
    if set(maps) != {"lotka_volterra", "projectile_motion"}:
        raise ValueError("The poster requires both systems")
    if any(info["skip"] != 4 for info in maps.values()):
        raise ValueError("The poster captions assume four frames per update")
    if (
        not maps["lotka_volterra"]["centered"]
        or not maps["projectile_motion"]["modal"]["available"]
    ):
        raise ValueError("Expected centered Lotka–Volterra and modal projectile coordinates")
    dimensions = pd.read_csv(base / "dimensions.csv")
    choices = pd.read_csv(base / "selection.csv").set_index("system")
    curves = pd.read_csv(symbolic / "test/curves.csv")
    dest = base / "poster"
    dest.mkdir(exist_ok=True)
    selection, panels = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    test, grid = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    examples, axes = plt.subplots(2, 2, height_ratios=(4, 1), figsize=(13, 6), layout="constrained")
    for col, (system, info) in enumerate(maps.items()):
        title = title_for(system)
        choice = choices.loc[system]
        assert choice.run == Path(info["run"]).name
        selection_panel(panels[col], dimensions, choice)
        panels[col].set_title(title)
        for ax, metric in zip(grid[:, col], ["r2", "nmse"]):
            forecast_panel(ax, curves[curves.system == system], metric)
        grid[0, col].set_title(title)
        _, data, windows = load_windows(Path(info["run"]))
        val = windows["val"]
        _, delta = parse_increments(info["increments"], info["width"])
        forecast = rollout(delta, val[:, 0], info["horizon"])
        simplified = transformed_forecast(info, val[:, 0])
        np.testing.assert_allclose(simplified, forecast, atol=1e-9, rtol=0)
        trajectory_panel(axes[0, col], val, forecast, info, data.windows["val"].starts)
        axes[0, col].set_title(title)
        ax = axes[1, col]
        ax.axis("off")
        for y, expr in zip([0.75, 0.25], equations(info)):
            ax.text(0.5, y, expr, ha="center", va="center", fontsize=13)
    for fig, ax in [(selection, panels[0]), (test, grid[0, 0])]:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(handles))
    examples.legend(
        handles=[
            Line2D([], [], marker="D", ls="", color=INK, label="Initial state"),
            Line2D([], [], marker="o", mfc="white", ls="", color=INK, label="Encoded observations"),
            Line2D([], [], color=INK, lw=2, label="Symbolic rollout  ·  4 frames per update"),
        ],
        loc="outside lower center",
        ncols=3,
    )
    save(selection, dest / "selection")
    save(test, dest / "test")
    save(examples, dest / "equations")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=int, nargs="?", default=2192847)
    args = parser.parse_args()
    with plt.rc_context(STYLE):
        render(Path("outputs/evaluation/unified/affine") / str(args.sweep))
