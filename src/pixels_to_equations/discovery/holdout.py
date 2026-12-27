"""Evaluate the frozen discovery result on test videos, without training or selection."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
import yaml

from pixels_to_equations.artifacts import sha256, verify
from pixels_to_equations.evaluation.modal import ModalMap

from .report import title_for
from .rollout import metrics, parse_increments, rollout
from .symbolic import load_windows, teacher_increments, window_indices


def freeze(runs, out):
    """Record both maps and their source fingerprints before opening either test split."""
    maps = json.loads((out / "selected.json").read_text())
    if maps.keys() != runs.keys():
        raise ValueError("The symbolic selection and reducer sweep cover different systems")
    splits = []
    files = [out.parent / "selection.csv", out / "selected.json", out / "scores.csv"]
    for system, run in runs.items():
        info = maps[system]
        config_path = run / "config.yaml"
        cfg = yaml.safe_load(config_path.read_text())
        data = cfg["data"]
        expected = (
            str(run),
            data["context_frames"],
            cfg["model"]["latent_dim"],
            data["frame_skip"],
            data["eval_horizon"],
        )
        actual = tuple(info[key] for key in ("run", "context", "width", "skip", "horizon"))
        if expected != actual:
            raise ValueError(f"Frozen map disagrees with the reducer for {system}")
        cache = Path(data["cache"])
        splits.extend([cache / "val.safetensors", cache / "test.safetensors"])
        files.extend(
            [
                config_path,
                run / "checkpoints/best.ckpt",
                cache / "metadata.json",
                cache / "train.safetensors",
            ]
        )
    # Freeze the selected model first. Pin evaluation inputs separately so
    # historical selections retain their original manifest and checksums.
    hashes = {str(path): sha256(path) for path in files}
    manifest = {"sha256": hashes, "systems": maps}
    dest = out / "test" / "frozen.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        if json.loads(dest.read_text()) != manifest:
            raise ValueError(
                f"Inputs changed since test evaluation. Preserve {dest} and its scores."
            )
    else:
        with dest.open("x") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
    split_file = dest.with_name("splits.json")
    if split_file.exists():
        recorded = json.loads(split_file.read_text())
        if set(recorded) != {str(p) for p in splits}:
            raise ValueError("Frozen split paths changed")
        for path in splits:
            verify(path, recorded[str(path)])
    else:
        if (dest.parent / "scores.csv").exists():
            raise ValueError("Missing split checksums for existing results. Restore splits.json.")
        values = {str(p): sha256(p) for p in splits}
        with split_file.open("x") as stream:
            stream.write(json.dumps(values, indent=2) + "\n")
    return maps


def transformed_forecast(info, initial):
    """Use saved transformation parameters only. Always return original q coordinates."""
    modal = info["modal"]
    if modal["available"]:
        transform = ModalMap(
            np.asarray(modal["coordinate_matrix"]),
            np.asarray(modal["offset"]),
            np.asarray(modal["transition"]),
            np.asarray(modal["bias"]),
            modal["identity_residual"],
        )
        return transform.rollout(initial, info["horizon"])
    if info["centered"]:
        center = np.asarray(info["centered"]["center"])
        variables = sp.symbols(f"u0:{info['width']}")
        updates = [sp.sympify(e) for e in info["centered"]["updates"]]
        step = sp.lambdify(variables, updates, modules="numpy")
        u = initial - center
        result = []
        for _ in range(info["horizon"]):
            u = np.column_stack(step(*u.T))
            result.append(u + center)
        return np.stack(result, axis=1)
    return None


def paired_endpoint_intervals(observed, predictor, symbolic, families, draws=2000):
    """Resample entire families together across starts, replicas and both forecasts."""
    _, group = np.unique(families, return_inverse=True)
    n = group.max() + 1
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    weights = weights[:, group] / len(group)
    variance = weights @ (observed**2) - (weights @ observed) ** 2
    if np.any(variance <= 0):
        raise ValueError("Undefined R² for a constant coordinate in a bootstrap sample")

    def endpoint(predicted):
        return 1 - ((weights @ ((predicted - observed) ** 2)) / variance).mean(axis=1)

    baseline, direct = endpoint(predictor), endpoint(symbolic)
    return np.quantile([baseline, direct, direct - baseline], [0.025, 0.975], axis=1).T


def score_system(system, run, info):
    model, data, windows = load_windows(run, test=True)
    test = data.windows["test"]
    histories = test.pairs.numpy()
    horizon, skip = test.horizon, test.skip
    index = window_indices(*histories.shape[:2], skip=skip, horizon=horizon)
    frames = histories[index][:, 1:, -data.frame_dim :]
    states = windows["test"]
    initial, observed = states[:, 0], states[:, 1:]
    _, delta = parse_increments(info["increments"], info["width"])
    predictor = rollout(lambda q: teacher_increments(model, q), initial, horizon)
    symbolic = rollout(delta, initial, horizon)
    replay = transformed_forecast(info, initial)
    discrepancy = None
    if replay is not None:
        np.testing.assert_allclose(replay, symbolic, atol=1e-9, rtol=0)
        discrepancy = float(np.max(np.abs(replay - symbolic)))
    families = data.families["test"].reshape(histories.shape[:2])[index][:, 0]
    if np.intersect1d(families, data.families["train"]).size:
        raise ValueError("Train and test families overlap")
    intervals = paired_endpoint_intervals(
        observed[:, -1], predictor[:, -1], symbolic[:, -1], families
    )
    summaries, curves = [], []
    for i, (name, forecast) in enumerate(
        [("Affine predictor", predictor), ("Direct PySR", symbolic)]
    ):
        r2, nmse = metrics(forecast, observed, frames, model, data.frame_variance)
        if not np.isfinite([r2, nmse]).all():
            raise ValueError(f"Nonfinite test scores for {system} {name}")
        ident = {"system": system, "model": name}
        summaries.append(
            {
                **ident,
                "videos": len(histories),
                "windows": len(states),
                "endpoint_frames": skip * horizon,
                "endpoint_r2": r2[-1],
                "lower_r2": intervals[i, 0],
                "upper_r2": intervals[i, 1],
                "mean_r2": r2.mean(),
                "forecast_nmse": nmse.mean(),
            }
        )
        for j in range(horizon):
            curves.append({**ident, "frames": skip * (j + 1), "r2": r2[j], "nmse": nmse[j]})
    contrast = {
        "system": system,
        "endpoint_r2_difference": summaries[1]["endpoint_r2"] - summaries[0]["endpoint_r2"],
        "lower": intervals[2, 0],
        "upper": intervals[2, 1],
        "max_transform_error": discrepancy,
    }
    return summaries, curves, contrast


def plot(curves, folder):
    systems = curves.system.unique()
    fig, grid = plt.subplots(
        2, len(systems), figsize=(5.4 * len(systems), 6.1), squeeze=False, layout="constrained"
    )
    for col, system in enumerate(systems):
        for ax, metric in zip(grid[:, col], ["r2", "nmse"]):
            for name, color, style in [
                ("Affine predictor", "#d95d28", "--"),
                ("Direct PySR", "#087e83", "-"),
            ]:
                points = curves[(curves.system == system) & (curves.model == name)]
                ax.plot(points.frames, points[metric], color=color, ls=style, lw=2, label=name)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(
                points.frames.to_numpy()[np.linspace(0, len(points) - 1, 7).round().astype(int)]
            )
            ax.margins(x=0)
            ax.ticklabel_format(useOffset=False, axis="y")
            ax.grid(axis="y", alpha=0.2)
        grid[0, col].set(title=title_for(system), ylabel="Test R² in reduced coordinates")
        grid[1, col].set(xlabel="Frames ahead", ylabel="Test NMSE in JEPA embeddings")
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    fig.savefig(folder / "test.png", dpi=160)
    plt.close(fig)


def report(scores, differences, folder):
    results = scores.rename(
        columns={
            "system": "System",
            "model": "Forecast",
            "videos": "Videos",
            "windows": "Starts",
            "endpoint_frames": "Frames ahead",
            "validation_r2": "Validation R²",
            "endpoint_r2": "Test R²",
            "mean_r2": "Mean test R²",
            "forecast_nmse": "Mean test NMSE",
        }
    ).drop(columns=["lower_r2", "upper_r2"])
    results["System"] = results["System"].map(title_for)
    paired = differences.rename(
        columns={
            "system": "System",
            "endpoint_r2_difference": "Δ test R²",
            "lower": "2.5%",
            "upper": "97.5%",
            "max_transform_error": "Max coordinate error",
        }
    )
    paired["System"] = paired["System"].map(title_for)
    history = ""
    if folder.parents[1].name == "2192847":
        history = (
            "Earlier exploratory notebooks evaluated older models on the same test videos. "
            "This split was held out from the current fit but has been inspected before.\n"
        )
    text = f"""# Test rollouts

The [frozen inputs](frozen.json) fix the checkpoints, equations and coordinate changes
before test scoring. Only training and validation data informed this selection.
{history}
## Forecast accuracy

{results.to_markdown(index=False, floatfmt=".6f")}

Validation and test R² refer to the final horizon. Each R² averages the scores of the
reduced coordinates equally. Mean scores average over all future steps. NMSE measures
decoded JEPA embedding error relative to training variance. Lower NMSE is better.

![Autonomous forecast accuracy by horizon](test.png)

## Paired endpoint comparison

{paired.to_markdown(index=False, floatfmt=("", ".6f", ".6f", ".6f", ".2e"))}

Δ test R² subtracts the affine predictor's endpoint score from the symbolic score.
The 95% percentile intervals use 2,000 paired bootstrap draws with seed 42. Each draw
resamples trajectory families, keeping their starts and replicas together across models.
Intervals cover test sampling variability for this fit. They exclude training variation.
Max coordinate error compares the transformed equations in the original coordinates
with the direct symbolic rollout across every test start and step.

[Scores and endpoint intervals](scores.csv) · [Paired differences](paired.csv) · [Curves](curves.csv)
"""
    (folder / "report.md").write_text(text)


def evaluate(runs, out):
    maps = freeze(runs, out)
    folder = out / "test"
    rows, curves, contrasts = [], [], []
    for system, run in runs.items():
        entries, points, comparison = score_system(system, run, maps[system])
        rows.extend(entries)
        curves.extend(points)
        contrasts.append(comparison)
    scores, curves, differences = pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(contrasts)
    validation = pd.read_csv(out / "scores.csv")
    chosen = validation[validation.selected | (validation.model == "Affine predictor")]
    scores = scores.merge(
        chosen[["system", "model", "endpoint_frames", "endpoint_r2"]].rename(
            columns={"endpoint_r2": "validation_r2"}
        ),
        on=["system", "model", "endpoint_frames"],
        how="left",
        validate="one_to_one",
    )
    if scores.validation_r2.isna().any():
        raise ValueError("Missing validation scores for the frozen selection")
    files = {"scores.csv": scores, "paired.csv": differences, "curves.csv": curves}
    for name, frame in files.items():
        path = folder / name
        if path.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(path), frame, check_dtype=False, rtol=1e-5, atol=1e-7
            )
    for name, frame in files.items():
        if not (folder / name).exists():
            frame.to_csv(folder / name, index=False)
    plot(curves, folder)
    report(scores, differences, folder)
    print(scores.to_string(index=False))
    print(differences.to_string(index=False))
