"""Replay the archived sweep and present matching discovery results for both systems."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
import torch
import yaml
from IPython.display import Math, display

from pixels_to_equations.data.latent_pairs import LatentPairs
from pixels_to_equations.discovery.figures import forecast_panel, selection_panel, trajectory_panel
from pixels_to_equations.discovery.report import affine_spectrum, display_equation
from pixels_to_equations.discovery.rollout import metrics, rollout
from pixels_to_equations.discovery.symbolic import teacher_increments, window_indices

from .reference import ROOT, SWEEP, TEST, load_reducer
from .style import show_table


def show_selection(system):
    choice = pd.read_csv(SWEEP / "selection.csv").set_index("system").loc[system]
    dimensions = pd.read_csv(SWEEP / "dimensions.csv")
    _fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    selection_panel(ax, dimensions, choice)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()

    show_table(
        ["Context", "Width", "Mean NMSE", "Cutoff", "Selection frequency"],
        [
            [
                choice.context,
                choice.width,
                choice.nmse,
                choice.cutoff,
                f"{choice.bootstrap_fraction:.1%}",
            ]
        ],
        precision=6,
    )
    return choice


def load_states(system, choice):
    """Verify the frozen choice and encode all observed histories in trajectory order."""
    torch.set_num_threads(1)
    model, info = load_reducer(system, verify_sweep=True)
    folder = ROOT / info["run"]
    assert (folder.name, info["context"], info["width"]) == (
        choice.run,
        choice.context,
        choice.width,
    )
    params = yaml.safe_load((folder / "config.yaml").read_text())["data"]
    cache = ROOT / params["cache"]
    data = ROOT / "data" / system
    M = info["width"]
    histories = LatentPairs(**{**params, "cache": str(cache), "root": str(data)})
    histories.setup("fit")
    Q = {}
    for split in ("train", "val"):
        inputs = histories.windows[split].pairs
        Q[split] = torch.cat([model(x) for x in inputs.split(128)]).double().numpy()
        assert Q[split].shape == (*inputs.shape[:2], M)
    show_table(
        ["JEPA", "Reducer", "Compression", "Train videos", "Validation videos"],
        [
            [
                cache.parents[1].name,
                folder.name,
                f"{model.hparams.input_dim} → {M}",
                len(Q["train"]),
                len(Q["val"]),
            ]
        ],
    )
    return model, info, histories, Q


def windows(states, info, count=None):
    idx = window_indices(*states.shape[:2], count, skip=info["skip"], horizon=info["horizon"])
    return states[idx]


def show_candidates(fits, winner):
    show_table(
        ["Seed", "Nodes", "Training MSE", "Fit time"],
        [
            [s, int(row.complexity), row.loss, f"{row.seconds:.1f} s"]
            for s, (row, _, _) in fits.items()
        ],
        precision=8,
        highlight=list(fits).index(winner),
    )


def show_spectra(fits, winner, q):
    spectra = []
    for seed, (_, inc, _) in fits.items():
        pairs = affine_spectrum([x + dx for x, dx in zip(q, inc)])
        values = [f"{a:.5f}" if b == 0 else f"{a:.5f}{b:+.5f}i" for a, b in pairs]
        spectra.append([seed, *values])
    show_table(
        ["Seed", "λ₁", "λ₂", "λ₃", "λ₄"],
        spectra,
        highlight=list(fits).index(winner),
        disable_numparse=True,
    )


def show_updates(updates, variable="q"):
    for i, expr in enumerate(updates):
        display(Math(rf"{variable}_{i}' = {display_equation(sp.sympify(expr))}"))


def show_centered(centered):
    display(Math(r"q_* = (" + ", ".join(f"{z:.6f}" for z in centered["center"]) + r")^\top"))
    show_updates(centered["updates"], "u")


def show_modes(modal):
    for i, (r, v) in enumerate(modal["updates"], 1):
        display(
            Math(
                rf"r_{i}'={display_equation(sp.sympify(r))},\qquad v_{i}'={display_equation(sp.sympify(v))}"
            )
        )


def validation_scores(model, histories, val, forecast, info):
    skip, horizon = info["skip"], info["horizon"]
    inputs = histories.windows["val"].pairs.numpy()
    idx = window_indices(*inputs.shape[:2], skip=skip, horizon=horizon)
    frames = inputs[idx][:, 1:, -histories.frame_dim :]
    baseline = rollout(lambda z: teacher_increments(model, z), val[:, 0], horizon)
    rows = []
    for name, predicted in [("Affine predictor", baseline), ("Direct PySR", forecast)]:
        r2, nmse = metrics(predicted, val[:, 1:], frames, model, histories.frame_variance)
        rows.append([name, r2[-1], r2.mean(), nmse.mean()])
    show_table(["Forecast", f"R² at +{skip * horizon}", "Mean R²", "Mean NMSE"], rows, precision=6)
    return rows


def show_trajectories(val, forecast, info, starts):
    _fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    trajectory_panel(ax, val, forecast, info, starts)
    plt.show()


def show_test(system, rows, horizon):
    def for_system(filename):
        df = pd.read_csv(TEST / filename)
        return df[df.system == system]

    scores = for_system("scores.csv")
    paired = for_system("paired.csv").iloc[0]
    curves = for_system("curves.csv")
    assert len(scores) == len(rows) and len(curves) == 2 * horizon
    np.testing.assert_allclose(
        scores.set_index("model").loc[[r[0] for r in rows], "validation_r2"], [r[1] for r in rows]
    )
    show_table(
        ["Forecast", "Val R²", "Test R²", "95% interval", "Mean test R²", "Mean test NMSE"],
        [
            [
                r.model,
                r.validation_r2,
                r.endpoint_r2,
                f"[{r.lower_r2:.5f}, {r.upper_r2:.5f}]",
                r.mean_r2,
                r.forecast_nmse,
            ]
            for r in scores.itertuples()
        ],
        precision=6,
    )
    print(
        f"Paired endpoint ΔR² (PySR − affine)  {paired.endpoint_r2_difference:+.6f}  [{paired.lower:+.6f}, {paired.upper:+.6f}]"
    )
    print(f"Maximum test difference after inversion  {paired.max_transform_error:.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for ax, metric in zip(axes, ["r2", "nmse"]):
        forecast_panel(ax, curves, metric)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    plt.show()
