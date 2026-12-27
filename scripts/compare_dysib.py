"""Matched validation trajectories for DySIB and Pixels to Equations, in observable units."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from safetensors.torch import load_file

from pixels_to_equations.data.latent_pairs import LatentPairs, matched_histories
from pixels_to_equations.discovery.symbolic import window_indices
from pixels_to_equations.models.dysib import DySIB
from pixels_to_equations.models.reduction import PredictiveAutoencoder

SKIP, HORIZON, MAX_CONTEXT = 4, 29, 3


def readout(train, labels, nonlinear):
    """Fit the same centered ridge head on each frozen representation, training split only."""
    z = train.flatten(0, 1).double()
    center, scale = z.mean(0), z.std(0).clamp_min(1e-10)
    m = z.size(1)
    weights = torch.randn(m, 512, generator=torch.Generator().manual_seed(42), dtype=z.dtype) * (
        2 / m**0.5
    )

    def features(x):
        x = (x.double() - center) / scale
        return torch.nn.functional.softplus(x @ weights) if nonlinear else x

    # Accumulate sufficient statistics so the random feature matrix stays small.
    y = torch.as_tensor(labels, dtype=z.dtype)
    intercept = y.mean(0)
    n = 512 if nonlinear else m
    total = z.new_zeros(n)
    gram = z.new_zeros(n, n)
    rhs = z.new_zeros(n, y.size(1))
    for batch, target in zip(z.split(4096), (y - intercept).split(4096), strict=True):
        f = features(batch)
        total += f.sum(0)
        gram += f.T @ f
        rhs += f.T @ target
    mean = total / len(z)
    gram -= torch.outer(total, mean)
    gram.diagonal().add_(1e-3)
    coef = torch.linalg.solve(gram, rhs)

    def predict(q):
        return torch.cat([(features(x) - mean) @ coef + intercept for x in q.split(128)])

    return predict


def affine_forecast(train, initial):
    """A shared one-step least-squares baseline fitted on encoded training observations."""
    source = train[:, :-SKIP].flatten(0, 1).double()
    target = train[:, SKIP:].flatten(0, 1).double()
    x, y = source.mean(0), target.mean(0)
    matrix = torch.linalg.lstsq(source - x, target - y, driver="gelsd").solution
    state = initial.double()
    future = []
    for _ in range(HORIZON):
        state = (state - x) @ matrix + y
        future.append(state)
    return torch.stack(future, dim=1)


def dysib_forecast(network, initial, samples=0):
    """Greedy residual update or mean of stochastic latent paths, initialized at posterior mean."""
    rng = torch.Generator().manual_seed(42)
    state = initial.repeat_interleave(max(samples, 1), dim=0)
    future = []
    for _ in range(HORIZON):
        delta, logvar = network.delta_decoder(state)
        state = state + delta
        if samples:
            state = state + (logvar * 0.5).exp() * torch.randn(state.shape, generator=rng)
        future.append(state.reshape(len(initial), -1, initial.size(-1)).mean(1))
    return torch.stack(future, dim=1)


def encode_dysib(model, frames, context):
    """Encode all histories ending at 8..127, including targets past the final training pair."""
    values = []
    for block in frames.split(24):
        x = matched_histories(block, SKIP, context, MAX_CONTEXT)
        x = x.reshape(-1, context, frames.size(-1))
        encoded = model(x)
        values.append(encoded.reshape(len(block), -1, encoded.size(-1)))
    return torch.cat(values)


def scores(predicted, truth):
    if predicted.shape != truth.shape or not torch.isfinite(truth).all():
        raise ValueError("Invalid forecast comparison")
    error = (predicted - truth).square().mean(0)
    r2 = 1 - error / truth.var(dim=0, correction=0)
    return r2.masked_fill(~torch.isfinite(r2), float("nan"))


def data_for(system, config, cache):
    data = LatentPairs(**{**config, "root": str(Path("data") / system)})
    data.setup("fit")
    meta = json.loads((cache / "metadata.json").read_text())["dataset"]
    if meta != json.loads((Path("data") / system / "metadata.json").read_text()):
        raise ValueError("DySIB and JEPA datasets differ")
    pixels = {}
    for split in ("train", "val"):
        batch = load_file(cache / f"{split}.safetensors")
        shape = data.windows[split].pairs.shape[:2]
        families = data.families[split].reshape(shape)[:, 0]
        if not np.array_equal(batch["video_id"].numpy() // meta["config"]["replicas"], families):
            raise ValueError("Mismatched trajectory order")
        pixels[split] = batch["pixels"]
    return data, pixels


@torch.inference_mode()
def compare(row, run, output, samples):
    config = yaml.safe_load((run / "config.yaml").read_text())
    dy_folder = Path(row.run)
    other = yaml.safe_load((dy_folder / "config.yaml").read_text())
    for cfg in (config, other):
        h = cfg["data"]
        if (
            h["frame_skip"],
            h["max_context_frames"],
            h["context_frames"],
            cfg["model"]["latent_dim"],
            cfg["seed_everything"],
        ) != (SKIP, MAX_CONTEXT, row.context, row.width, row.seed):
            raise ValueError("Incompatible checkpoint configuration")
    if other["data"]["disjoint"] or config["data"]["eval_horizon"] != HORIZON:
        raise ValueError("Forecast intervals differ")
    data, pixels = data_for(row.system, config["data"], Path(other["data"]["cache"]))
    ours = PredictiveAutoencoder.load_from_checkpoint(
        run / "checkpoints/best.ckpt", map_location="cpu", weights_only=True
    ).eval()
    dy = DySIB.load_from_checkpoint(
        dy_folder / "checkpoints/last.ckpt", map_location="cpu", weights_only=True
    ).eval()
    shape = data.windows["val"].pairs.shape[:2]
    idx = window_indices(*shape, skip=SKIP, horizon=HORIZON)
    truth = torch.from_numpy(data.labels["val"].reshape(*shape, -1)[idx][:, 1:]).double()
    for method in ("Pixels to Equations", "DySIB"):
        if method == "DySIB":
            states = {s: encode_dysib(dy, f, row.context) for s, f in pixels.items()}
        else:
            states = {
                s: torch.cat([ours(x) for x in data.windows[s].pairs.split(128)])
                for s in ("train", "val")
            }
        train = states["train"]
        val = states["val"][idx]
        initial = val[:, 0]
        forecasts = {
            "Encoded observations": val[:, 1:],
            "Native": ours.rollout(initial, HORIZON)
            if method != "DySIB"
            else dysib_forecast(dy.network, initial),
            "Shared affine": affine_forecast(train, initial),
        }
        if method == "DySIB" and samples:
            forecasts[f"Stochastic mean ({samples})"] = dysib_forecast(dy.network, initial, samples)
        for probe in ("Linear", "Random features"):
            decode = readout(train, data.labels["train"], probe == "Random features")
            for label, latent in forecasts.items():
                decoded = decode(latent)
                values = scores(decoded, truth)
                failed = (~torch.isfinite(decoded).all(-1)).sum(0)
                for step, vector in enumerate(values, 1):
                    output.append(
                        dict(
                            system=row.system,
                            context=row.context,
                            width=row.width,
                            seed=row.seed,
                            method=method,
                            run=str(dy_folder if method == "DySIB" else run),
                            probe=probe,
                            forecast=label,
                            frames=step * SKIP,
                            failed_windows=failed[step - 1].item(),
                            observable_r2=vector[:2].mean().item(),
                            **dict(zip(data.names, vector.tolist(), strict=True)),
                        )
                    )


def report_comparison(summary, runs, dy, folder):
    keys = ["system", "context", "width", "seed"]
    native = summary[summary.forecast == "Native"]
    table = native.pivot(index=keys, columns=["method", "probe"], values="mean_r2")
    table.columns = [" ".join(pair) for pair in table.columns]
    paired = dy[keys + ["final_mi_bits"]].merge(table.reset_index(), on=keys, validate="1:1")
    paired["nmse"] = [
        runs.loc[(f"{r.system}-ctx{r.context}", r.width, r.seed), "nmse"]
        for r in paired.itertuples()
    ]
    paired.sort_values(keys).to_csv(folder / "paired.csv", index=False)

    systems = sorted(native.system.unique())
    fig, axes = plt.subplots(
        len(systems), 2, figsize=(11, 3.2 * len(systems)), squeeze=False, layout="constrained"
    )
    for row, system in zip(axes, systems, strict=True):
        for ax, probe in zip(row, ["Linear", "Random features"], strict=True):
            part = native[(native.system == system) & (native.probe == probe)]
            reference = ax.axhline(1, color="#778596", lw=1.2, ls="--", label="Mean target")
            for method, color, offset in [
                ("Pixels to Equations", "#007779", -0.09),
                ("DySIB", "#c64a16", 0.09),
            ]:
                errors = 1 - part[part.method == method].pivot(
                    index=["context", "width"], columns="seed", values="mean_r2"
                )
                x = np.arange(len(errors))
                ax.scatter(x + offset, errors.mean(axis=1, skipna=False), color=color, label=method)
            ax.set_xticks(x, [f"{c}×{w}" for c, w in errors.index])
            name = "Lotka–Volterra" if system == "lotka_volterra" else "Projectile motion"
            ax.set(title=f"{name}   ·   {probe}", yscale="log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.16)
        row[0].set_ylabel("1 − mean R²   ↓")
        # Match the two readout scales within each system.
        lo, hi = zip(*(ax.get_ylim() for ax in row), strict=True)
        for ax in row:
            ax.set_ylim(min(lo), max(hi))
    for ax in axes[-1]:
        ax.set_xlabel("Context frames × latent width")
    fig.legend(
        handles=[*axes[0, 0].collections, reference],
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/benchmarks/dysib/report"))
    parser.add_argument("--sweep", type=int, default=2192847)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks/dysib/comparison"))
    args = parser.parse_args()
    base = Path("outputs/evaluation/unified/affine") / str(args.sweep)
    reducers = Path("outputs/reduction/unified/affine") / str(args.sweep)
    runs = pd.read_csv(base / "runs.csv", dtype={"run": str}).set_index(["case", "width", "seed"])
    dy = pd.read_csv(args.report / "runs.csv")
    dy = dy[(dy.preprocessing == "Standardized") & (dy.pairing == "Shift 1")]
    if dy.empty or dy.duplicated(["system", "context", "width", "seed"]).any():
        raise ValueError("Need one standardized, shifted DySIB model for each compared cell")
    output = []
    for row in dy.itertuples():
        case = f"{row.system}-ctx{row.context}"
        rid = runs.loc[(case, row.width, row.seed), "run"]
        run = reducers / f"q{row.width}" / f"{case}-q{row.width}-seed{row.seed}" / rid
        print(run, flush=True)
        compare(row, run, output, args.samples)
    args.output.mkdir(exist_ok=True, parents=True)
    curves = pd.DataFrame(output)
    curves.to_csv(args.output / "curves.csv", index=False)
    keys = ["system", "context", "width", "seed", "method", "probe", "forecast"]
    # Never average successful prefixes alone or replace a missing endpoint with the last finite value.
    summary = (
        curves.groupby(keys)
        .agg(
            mean_r2=("observable_r2", lambda v: v.to_numpy().mean()),
            endpoint_r2=("observable_r2", lambda v: v.iloc[-1]),
            max_failed_windows=("failed_windows", "max"),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "scores.csv", index=False)
    selected = pd.read_csv(base / "selection.csv")[["system", "context", "width"]]
    anchors = summary.merge(selected, on=["system", "context", "width"])
    anchors.to_csv(args.output / "matched.csv", index=False)
    report_comparison(summary, runs, dy, args.output)
    print(anchors[anchors.probe == "Random features"].to_string(index=False))


if __name__ == "__main__":
    main()
