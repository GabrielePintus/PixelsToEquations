"""Re-evaluate best reducer checkpoints on matched validation starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from evaluate_sweep import load_model, probe

from pixels_to_equations.data.latent_pairs import LatentPairs
from pixels_to_equations.evaluation.reduction import predictor_metrics, predictor_rollouts


@torch.inference_mode()
def evaluate(path, data):
    model = load_model(path)
    forecast, affine, observed, target = predictor_rollouts(data, model)
    values = predictor_metrics(forecast, affine, observed)
    row = {name.removeprefix("val/"): value.item() for name, value in values.items()}
    for label, q in [("forecast", forecast), ("affine", affine)]:
        decoded = model.decoder(q.float())[..., -data.frame_dim :]
        error = (decoded - target).square().mean(dim=(0, 2)) / data.frame_variance
        row[label + "_nmse"] = error.mean().item()
        row[label + "_endpoint_nmse"] = error[-1].item()
    if data.labels:
        row.update(probe(model, data))
    return row


def collect(root, probes):
    rows, datasets = [], {}
    for folder in sorted(root.glob("task-*/*/*/checkpoints")):
        run = folder.parent.name
        config = yaml.safe_load((folder.parent / "config.yaml").read_text())
        model, params = config["model"], config["data"]
        system = Path(params["cache"]).parts[1]
        key = (system, params["cache"], params["context_frames"])
        if key not in datasets:
            data = LatentPairs(**{**params, "root": f"data/{system}" if probes else None})
            data.setup("fit")
            datasets[key] = data
        (summary,) = folder.parents[2].glob(f"wandb/run-*-{run}/files/wandb-summary.json")
        logged = json.loads(summary.read_text())
        last = torch.load(folder / "last.ckpt", map_location="cpu", weights_only=True)
        if last["global_step"] != 5000 or logged["trainer/global_step"] != 4999:
            raise ValueError(f"Incomplete run {run}")
        decay, predictor_decay = [
            g["weight_decay"] for g in last["optimizer_states"][0]["param_groups"]
        ]
        np.testing.assert_allclose(
            [decay, predictor_decay], [model["weight_decay"], model["predictor_weight_decay"]]
        )
        best = torch.load(folder / "best.ckpt", map_location="cpu", weights_only=True)
        saved = next(
            s["best_model_score"]
            for s in best["callbacks"].values()
            if s["monitor"] == "val/forecast_nmse"
        )
        row = evaluate(folder / "best.ckpt", datasets[key])
        np.testing.assert_allclose(row["forecast_nmse"], float(saved), rtol=2e-5)
        rows.append(
            {
                "system": system,
                "context": params["context_frames"],
                "width": model["latent_dim"],
                "hidden": model["predictor_dim"] if model["predictor"] == "mlp" else 0,
                "decay": decay,
                "predictor_decay": predictor_decay,
                "seed": config["seed_everything"],
                "run": run,
                "step": best["global_step"],
                **row,
            }
        )
    if not rows:
        raise ValueError(f"No ablation checkpoints under {root}")
    return pd.DataFrame(rows)


def plot(scores, output):
    import matplotlib.pyplot as plt

    systems = list(scores.groupby("system"))
    fig, grid = plt.subplots(
        2, len(systems), figsize=(5.6 * len(systems), 7.3), squeeze=False, layout="constrained"
    )
    for col, (name, data) in enumerate(systems):
        widths = sorted(data.hidden.unique())
        labels = ["Affine" if w == 0 else f"MLP {w}" for w in widths]
        grid[0, col].set_title(name.replace("_", " ").title(), weight="bold", pad=10)
        for ax, metrics in zip(
            grid[:, col],
            [
                ("forecast_nmse", "affine_nmse"),
                ("predictor_endpoint_r2", "affine_endpoint_r2"),
            ],
        ):
            for key, offset, color, label in zip(
                metrics,
                (-0.11, 0.11),
                ("#087e83", "#cb5525"),
                ("Trained predictor", "Affine approximation"),
            ):
                values = data.pivot(index="hidden", columns="seed", values=key).loc[widths].values
                x = np.arange(len(widths)) + offset
                ax.scatter(np.repeat(x, values.shape[1]), values.ravel(), c=color, alpha=0.52, s=22)
                ax.scatter(x, values.mean(axis=1), c=color, marker="_", s=230, lw=2.8, label=label)
            ax.set(xticks=range(len(widths)), xticklabels=labels, xlim=(-0.45, len(widths) - 0.55))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.15)
        grid[0, col].set(yscale="log", ylabel="Mean decoded NMSE · 30 steps")
        grid[1, col].set(ylabel="Reduced state R² · 120 frames", ylim=(0.3, 1.03))
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        title="Dots show seeds. Bars show means. MLP labels give hidden units.",
        frameon=False,
    )
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    scores = collect(args.root, args.probes)
    keys = ["system", "context", "width", "hidden", "decay", "predictor_decay"]
    groups = scores.groupby(keys)
    if not all(sorted(g.seed) == [0, 1, 2] for _, g in groups):
        raise ValueError("Expected seeds 0, 1 and 2 exactly once for each configuration")
    metrics = list(scores.loc[:, "predictor_mean_r2":])
    summary = groups[metrics].mean().join(groups.forecast_nmse.std().rename("seed_sd"))
    output = Path("outputs/evaluation/ablation") / args.root.name
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv")
    plot(scores, output)
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
