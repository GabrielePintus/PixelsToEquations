"""Summarize matched DySIB conditional sweeps. No physical labels or test data."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def collect(roots):
    rows = []
    for root in roots:
        files = sorted(root.glob("*/*/validation.csv"))
        if not files:
            raise ValueError(f"No completed sweep runs in {root}")
        for path in files:
            folder = path.parent
            cfg = yaml.safe_load((folder / "config.yaml").read_text())
            data, model = cfg["data"], cfg["model"]
            meta = json.loads((Path(data["cache"]) / "metadata.json").read_text())
            metrics = pd.read_csv(path).iloc[0].to_dict()
            if not (folder / "checkpoints/last.ckpt").exists() or not np.isfinite(
                metrics["final_mi_bits"]
            ):
                raise ValueError(f"Incomplete run {folder}")
            rows.append(
                {
                    "system": meta["dataset"]["config"].get("environment", "lotka_volterra"),
                    "context": data["context_frames"],
                    "width": model["latent_dim"],
                    "preprocessing": "Standardized" if cfg.get("standardize") else "Original",
                    "pairing": "Disjoint" if data["disjoint"] else "Shift 1",
                    "seed": cfg["seed_everything"],
                    "pixels": f"{meta['mode']}{meta['size']}",
                    "skip": data["frame_skip"],
                    "max_context": data["max_context_frames"],
                    "batch_size": data["batch_size"],
                    "validation_batches": data["validation_batches"],
                    "lr": model["lr"],
                    "gamma": model["gamma"],
                    **metrics,
                    "run": str(folder),
                }
            )
    scores = pd.DataFrame(rows)
    for field in (
        "steps",
        "pixels",
        "skip",
        "max_context",
        "batch_size",
        "validation_batches",
        "lr",
        "gamma",
    ):
        if scores[field].nunique() != 1:
            raise ValueError(f"Unmatched {field} across runs")
    keys = ["system", "preprocessing", "pairing", "context", "width"]
    if scores.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate run for a seed and configuration")
    grouped = scores.groupby(keys)
    if grouped.seed.apply(lambda series: tuple(sorted(series))).nunique() != 1:
        raise ValueError("Seed sets differ across cells")
    stats = grouped.final_mi_bits.agg(["mean", "std", "count"]).reset_index()
    return scores.sort_values(keys + ["seed"]), stats


def plot(stats, folder, batch_size):
    systems = stats.system.unique()
    fig, axes = plt.subplots(
        len(systems), 3, figsize=(12, 3.3 * len(systems)), squeeze=False, layout="constrained"
    )
    colors = {"Original": "#677789", "Standardized": "#087e83"}
    handles = {}
    for system, row in zip(systems, axes):
        subset = stats[stats.system == system]
        for ax, (fixed, value, x) in zip(
            row, [("context", 2, "width"), ("width", 2, "context"), ("width", 4, "context")]
        ):
            points = subset[subset[fixed] == value]
            for (prep, pairing), curve in points.groupby(["preprocessing", "pairing"]):
                line = ax.errorbar(
                    curve[x],
                    curve["mean"],
                    yerr=curve["std"].fillna(0),
                    color=colors[prep] if pairing == "Shift 1" else "#d55722",
                    marker="D" if pairing == "Disjoint" else "o",
                    lw=2,
                    ms=5,
                    capsize=3,
                    linestyle="--" if pairing == "Disjoint" else "-",
                )
                handles[f"{prep} · {pairing}"] = line
            ax.set(
                ylim=(-0.35, np.log2(batch_size) + 0.25),
                xticks=sorted(points[x].unique()),
                xlabel="Latent width" if x == "width" else "Context frames",
                title=f"{'Lotka–Volterra' if system == 'lotka_volterra' else 'Projectile'}  ·  {fixed} = {value}",
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
        row[0].set_ylabel("Validation InfoNCE (bits)")
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
    )
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    scores, stats = collect(args.roots)
    args.output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output / "runs.csv", index=False)
    stats.to_csv(args.output / "summary.csv", index=False)
    plot(stats, args.output, scores.batch_size.iloc[0])
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
