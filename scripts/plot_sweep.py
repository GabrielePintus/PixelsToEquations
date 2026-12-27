"""Plot validation results locally after evaluate_sweep.py --probes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sweep_reduction import CASES


def rows(folder, name, case):
    with (folder / name).open() as stream:
        return [r for r in csv.DictReader(stream) if r["case"] == case]


def plot(folder):
    widths = np.arange(1, 9)
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, 8))
    ink, highlight = "#153451", "#b54323"
    fig, grid = plt.subplots(4, 3, figsize=(13, 12), layout="constrained")
    fig.suptitle(
        "Predictive sufficiency  /  validation rollouts", color=ink, weight="bold", size=17
    )
    for col, (system, context, _) in enumerate(CASES):
        case = f"{system}-ctx{context}"
        name = "Lotka–Volterra" if col < 2 else "Projectile motion"
        error = np.load(folder / f"{case}.npy")
        scores = error.mean(axis=(2, 3))
        means = scores.mean(axis=1)
        selected = next(
            int(r["width"]) for r in rows(folder, "dimensions.csv", case) if r["selected"] == "True"
        )
        ax, rec, rollout, probe = grid[:, col]
        ax.set_title(
            f"{name}  ·  {context} frame" + ("s" if context == 2 else ""),
            color=ink,
            weight="bold",
            pad=12,
        )
        for panel in grid[:, col]:
            panel.spines[["top", "right"]].set_visible(False)
            panel.grid(axis="y", alpha=0.18)
            panel.set_axisbelow(True)
            if panel is not rollout:
                panel.set(xticks=widths, xlabel="Bottleneck dimension")
                panel.axvline(selected, color=highlight, alpha=0.24)
        ax.plot(widths, scores, ".", color=ink, alpha=0.4)
        ax.plot(widths, means, "o-", color=ink, ms=4)
        ax.axhline(means.min() + 0.01, color=highlight, ls="--", lw=1.2)
        ax.scatter(selected, means[selected - 1], color=highlight, s=48, zorder=5)
        ax.text(
            0.96,
            0.90,
            f"Selected m = {selected}",
            transform=ax.transAxes,
            color=highlight,
            ha="right",
            va="top",
            weight="bold",
        )
        ax.set(yscale="log", ylabel="Mean forecast NMSE")
        runs = rows(folder, "runs.csv", case)
        initial = np.array([float(r["initial_nmse"]) for r in runs]).reshape(8, 3)
        rec.plot(widths, initial, ".", color=ink, alpha=0.4)
        rec.plot(widths, initial.mean(axis=1), "o-", color=ink, ms=4)
        rec.set(yscale="log", ylabel="Initial reconstruction NMSE")
        for width, curve, color in zip(widths, error.mean(axis=(1, 2)), colors):
            rollout.plot(
                4 * np.arange(1, 31),
                curve,
                label=str(width),
                color=color,
                lw=2.6 if width == selected else 1.3,
            )
        rollout.set(yscale="log", xlabel="Frames ahead", ylabel="Forecast NMSE", xlim=(4, 120))
        rollout.legend(fontsize=8, ncol=4, frameon=False, loc="best")
        labels = rows(folder, "probes.csv", case)
        for metric in dict.fromkeys(r["metric"] for r in labels):
            if metric == "probe/mean_r2":
                continue
            values = [float(r["r2"]) for r in labels if r["metric"] == metric]
            probe.plot(
                widths,
                np.reshape(values, (8, 3)).mean(axis=1),
                "o-",
                ms=4,
                label=metric.split("/")[1].removesuffix("_r2"),
            )
        probe.set(xlabel="Bottleneck dimension", ylabel="Linear probe R²")
        probe.legend(fontsize=9, frameon=False, ncol=2)
    fig.savefig(folder / "sweep.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, default=Path("outputs/evaluation/predictive"), nargs="?"
    )
    plot(parser.parse_args().folder)
