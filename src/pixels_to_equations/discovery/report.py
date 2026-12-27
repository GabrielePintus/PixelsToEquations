"""Replay cached PySR maps and compare with the frozen predictor on the same videos."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

from pixels_to_equations.evaluation.modal import modal_form

from .rollout import metrics, parse_increments, rollout, validated_map
from .symbolic import fit_frontier, load_windows, teacher_increments, window_indices


def candidates(train, run, folder, seeds):
    """Check all losses and choose a map without consulting validation scores."""
    maps = {}
    for seed in seeds:
        frontier = fit_frontier(
            train, run=str(run), folder=folder / f"direct-{seed}", seed=seed, cache_only=True
        )
        best = frontier.sort_values(["loss", "complexity"]).iloc[0]
        expr, delta = validated_map(best, "direct", train[:, 0], train[:, 1:])
        maps[seed] = best, expr, delta
    winner = min(maps, key=lambda s: (maps[s][0].loss, maps[s][0].complexity, s))
    return winner, maps


def modal_result(updates, initial, forecast, *, context=None):
    """Try the same exact coordinate transformation on any selected symbolic map."""
    variables = sp.symbols(f"q0:{len(updates)}")
    modes, reason = modal_form(updates, variables, pair_real=context == 2)
    if modes is None:
        return {"available": False, "reason": reason}
    replay = modes.rollout(initial, forecast.shape[1])
    difference = np.max(np.abs(replay - forecast))
    np.testing.assert_allclose(replay, forecast, atol=1e-9, rtol=0)
    return {
        "available": True,
        "condition_number": float(np.linalg.cond(modes.T)),
        "identity_residual": float(modes.residual),
        "max_rollout_difference": float(difference),
        "coordinate_matrix": modes.T.tolist(),
        "offset": modes.offset.tolist(),
        "transition": modes.B.tolist(),
        "bias": modes.c.tolist(),
        "updates": [[str(r), str(v)] for r, v in modes.equations()],
    }


def affine_spectrum(updates):
    """Keep distinct real modes visible even when the pair decomposition declines a map."""
    variables = sp.symbols(f"q0:{len(updates)}")
    jac = sp.Matrix(updates).jacobian(variables)
    if jac.free_symbols:
        return None
    values = np.linalg.eigvals(np.asarray(jac, dtype=float))
    return [[x.real.item(), x.imag.item()] for x in sorted(values, key=lambda x: (x.real, x.imag))]


def center_phases(increments, initial, forecast):
    """Translate a mixture of affine and sine-of-affine increments to a common zero."""
    variables = sp.symbols(f"q0:{len(increments)}")
    phases, amplitudes = [], {}
    for i, inc in enumerate(increments):
        scale, term = inc.as_independent(*variables, as_Add=False)
        if term.func == sp.sin:
            amplitudes[i] = scale
            phases.append(term.args[0])
        else:
            phases.append(inc)
    if not amplitudes:
        return None
    phase = sp.Matrix(phases)
    K = phase.jacobian(variables)
    b = phase.subs(dict.fromkeys(variables, 0))
    if (
        K.free_symbols
        or b.free_symbols
        or any(sp.simplify(e) != 0 for e in phase - K * sp.Matrix(variables) - b)
    ):
        return None
    matrix = np.asarray(K, dtype=float)
    if np.linalg.cond(matrix) > 1e6:
        return None
    center = np.linalg.solve(matrix, -np.asarray(b, dtype=float).ravel())
    u = sp.symbols(f"u0:{len(increments)}")
    changes = K * sp.Matrix(u)
    for i, scale in amplitudes.items():
        changes[i] = scale * sp.sin(changes[i])
    fn = sp.lambdify(u, list(changes), modules="numpy")
    replay = rollout(lambda z: np.column_stack(fn(*z.T)), initial - center, forecast.shape[1])
    replay += center
    np.testing.assert_allclose(replay, forecast, atol=1e-9, rtol=0)
    return {
        "center": center.tolist(),
        "updates": [str(v + d) for v, d in zip(u, changes)],
        "max_rollout_difference": float(np.max(np.abs(replay - forecast))),
    }


def evaluate_system(system, run, out, seeds, train_windows=4096):
    model, data, windows = load_windows(run, train_windows=train_windows)
    train, val = windows["train"], windows["val"]
    winner, maps = candidates(train, run, out / system, seeds)
    validation = data.windows["val"]
    skip, horizon = validation.skip, validation.horizon
    histories = validation.pairs.numpy()
    idx = window_indices(*histories.shape[:2], skip=skip, horizon=horizon)
    frames = histories[idx][:, 1:, -data.frame_dim :]
    details = {
        "run": str(run),
        "context": data.hparams.context_frames,
        "width": train.shape[-1],
        "training_windows": len(train),
        "validation_windows": len(val),
        "validation_videos": len(histories),
        "skip": skip,
        "horizon": horizon,
        "selected_seed": winner,
        "spectra": {},
    }
    rows, curves, equations = [], [], []

    def record(label, delta, seed=None, best=None):
        forecast = rollout(delta, val[:, 0], horizon)
        r2, nmse = metrics(forecast, val[:, 1:], frames, model, data.frame_variance)
        if not np.isfinite([r2, nmse]).all():
            raise ValueError(f"Nonfinite forecast for {system} {label} {seed}")
        ident = {"system": system, "model": label, "seed": seed, "selected": seed == winner}
        rows.append(
            {
                **ident,
                "nodes": None if best is None else int(best.complexity),
                "seconds": None if best is None else float(best.seconds),
                "train_mse": None if best is None else float(best.loss),
                "endpoint_frames": skip * horizon,
                "endpoint_r2": r2[-1],
                "mean_r2": r2.mean(),
                "forecast_nmse": nmse.mean(),
            }
        )
        for step in range(horizon):
            curves.append(
                {**ident, "frames": skip * (step + 1), "r2": r2[step], "nmse": nmse[step]}
            )
        return forecast

    record("Affine predictor", lambda q: teacher_increments(model, q))
    for seed, (best, expr, delta) in maps.items():
        forecast = record("Direct PySR", delta, seed, best)
        updates = [sp.Symbol(f"q{i}") + e for i, e in enumerate(expr)]
        spectrum = affine_spectrum(updates)
        if spectrum is not None:
            details["spectra"][seed] = spectrum
        equations.append(
            {
                "system": system,
                "seed": seed,
                "selected": seed == winner,
                "increments": best.equation,
                **{f"q{i}(t+{skip})": str(e) for i, e in enumerate(updates)},
            }
        )
        if seed == winner:
            details["increments"] = best.equation
            details["modal"] = modal_result(
                updates, val[:, 0], forecast, context=details["context"]
            )
            details["centered"] = center_phases(expr, val[:, 0], forecast)
    return rows, curves, equations, details


def title_for(system):
    return system.replace("_", " ").capitalize().replace("Lotka volterra", "Lotka–Volterra")


def plot(curves, systems, out):
    fig, grid = plt.subplots(
        2, len(systems), figsize=(5.4 * len(systems), 6.3), squeeze=False, layout="constrained"
    )
    for col, (system, info) in enumerate(systems.items()):
        group = curves[curves.system == system]
        for ax, metric in zip(grid[:, col], ["r2", "nmse"]):
            baseline = group[group.model == "Affine predictor"]
            selected = group[group.selected]
            spread = (
                group[group.model == "Direct PySR"].groupby("frames")[metric].agg(["min", "max"])
            )
            ax.fill_between(
                spread.index,
                spread["min"],
                spread["max"],
                alpha=0.18,
                color="#087e83",
                label="PySR seed range",
            )
            ax.plot(
                baseline.frames,
                baseline[metric],
                color="#d95d28",
                ls="--",
                lw=1.8,
                label="Affine predictor",
            )
            ax.plot(selected.frames, selected[metric], color="#087e83", lw=2, label="Selected PySR")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.set_xlim(selected.frames.min(), selected.frames.max())
            ax.set_xticks(np.unique(np.linspace(1, info["horizon"], 7).round() * info["skip"]))
            ax.ticklabel_format(useOffset=False, axis="y")
        grid[0, col].set(
            title=f"{title_for(system)}   ·   K = {info['context']}, M = {info['width']}",
            ylabel="Reduced state R²",
        )
        grid[1, col].set(xlabel="Frames ahead", ylabel="Decoded embedding NMSE")
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False
    )
    fig.savefig(out / "validation.png", dpi=160)
    plt.close(fig)


def display_equation(expr):
    """Round nested coefficients for display only, including inside trig functions."""
    rounded = expr.xreplace({c: c.evalf(6) for c in expr.atoms(sp.Float)})
    return sp.latex(rounded, min=-2, max=3)


def report(scores, systems, out):
    lines = [
        "# Direct symbolic regression on predictive embeddings",
        "",
        (
            "Each equation search starts from observed training states and fits the entire "
            "rollout jointly. The winning seed minimizes training rollout MSE, with ties "
            "broken by expression size. Validation compares autonomous forecasts with "
            "observed states. The shaded range spans search seeds for a single frozen reducer."
        ),
        "",
        "![Validation by forecast horizon](validation.png)",
        "",
        (
            "R² gives each reduced coordinate equal weight. NMSE measures the newest decoded "
            "JEPA embedding and averages all future steps. Coefficients are rounded only for "
            "display. [Full equations](equations.csv) · [Scores](scores.csv) · [Selected maps](selected.json)"
        ),
    ]
    for system, info in systems.items():
        skip, horizon = info["skip"], info["horizon"]
        rows = scores[scores.system == system]
        lines += [
            "",
            f"## {title_for(system)}",
            "",
            (
                f"Reducer `{info['run'].split('/')[-1]}` uses {info['context']} input "
                f"frame{'s' if info['context'] != 1 else ''} and {info['width']} coordinates. PySR trained on "
                f"{info['training_windows']:,} windows. We score {info['validation_windows']:,} "
                f"windows from {info['validation_videos']} videos over {horizon} updates."
            ),
            "",
            f"| Model | Nodes | Fit time | Train MSE | R² at +{skip * horizon} | Mean R² | Mean NMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows.itertuples():
            label, stats = row.model, "— | — | —"
            if pd.notna(row.seed):
                label += f" · seed {int(row.seed)}"
                if row.selected:
                    label = f"**{label}**"
                stats = f"{int(row.nodes)} | {row.seconds:.1f} s | {row.train_mse:.8g}"
            lines.append(
                f"| {label} | {stats} | {row.endpoint_r2:.6f} | {row.mean_r2:.6f} | "
                f"{row.forecast_nmse:.6f} |"
            )
        lines += ["", "### Selected map", "", "All variables on the right use frame $t$.", ""]
        expr, _ = parse_increments(info["increments"], info["width"])
        for i, inc in enumerate(expr):
            rhs = display_equation(sp.Symbol(f"q{i}") + inc)
            lines.extend([f"$$q_{{{i}}}(t+{skip}) = {rhs}$$", ""])
        if info["spectra"]:
            lines += [
                "### Eigenvalues of the affine updates",
                "",
                "Each row lists the eigenvalues for one search seed.",
                "",
            ]
            for seed, spectrum in info["spectra"].items():
                values = [f"{a:.6f}" if not b else f"{a:.6f}{b:+.6f}i" for a, b in spectrum]
                lines.append(f"- Seed {seed} has " + ", ".join(values) + ".")
            lines.append("")
        modal = info["modal"]
        if modal["available"]:
            real_count = sum(b == 0 for _, b in info["spectra"][info["selected_seed"]])
            if real_count:
                lines += [
                    (
                        "The selected two-frame context motivates writing the two real modes "
                        "as one coordinate and its displacement. This is a choice of representation. "
                        "The two modes can also evolve independently as scalar equations. "
                        "The first pair below contains those real modes."
                    ),
                    "",
                ]
            lines += [
                "### Equivalent modal coordinates",
                "",
                (
                    f"A prime advances {skip} frames. Each $v_i$ is the per-update displacement "
                    "of $r_i$ in the learned basis. The coefficients are in latent units. "
                    "The change of basis uses only the fitted map. The largest absolute difference "
                    f"after inversion was {modal['max_rollout_difference']:.2e} across validation rollouts."
                ),
                "",
            ]
            for i, (_, velocity) in enumerate(modal["updates"], 1):
                rhs = display_equation(sp.sympify(velocity))
                lines.extend([rf"$$r_{i}'=r_{i}+v_{i},\quad v_{i}'={rhs}$$", ""])
        elif info["centered"]:
            centered = info["centered"]
            origin = ", ".join(f"{z:.6g}" for z in centered["center"])
            lines += [
                "### Equivalent centered coordinates",
                "",
                (
                    rf"Use $u=q-q_*$ with $q_*=({origin})^\top$. "
                    "Solving for zero affine increments and zero sine arguments removes the "
                    "constant terms. The largest absolute change in the validation rollouts "
                    f"after translation back was {centered['max_rollout_difference']:.2e}."
                ),
                "",
            ]
            for i, e in enumerate(centered["updates"]):
                rhs = display_equation(sp.sympify(e))
                lines.extend([f"$$u_{{{i}}}(t+{skip}) = {rhs}$$", ""])
        else:
            lines += [f"The modal decomposition did not apply ({modal['reason']}).", ""]
    (out / "report.md").write_text("\n".join(lines))


def evaluate(runs, out, seeds, train_windows=4096):
    scores, curves, equations, systems = [], [], [], {}
    for system, run in runs.items():
        rows, points, maps, systems[system] = evaluate_system(
            system, run, out, seeds, train_windows
        )
        scores.extend(rows)
        curves.extend(points)
        equations.extend(maps)
    scores, curves = pd.DataFrame(scores), pd.DataFrame(curves)
    if (out / "test/frozen.json").exists():
        # A replay must never replace a frozen selection, even with a different seed list.
        previous = json.loads((out / "test/frozen.json").read_text())["systems"]
        if previous != json.loads((out / "selected.json").read_text()):
            raise ValueError("Selected equations disagree with the frozen manifest")
        for system, result in systems.items():
            for key in ("run", "increments", "selected_seed", "training_windows"):
                if result[key] != previous[system][key]:
                    raise ValueError("Frozen selection changed. Use another output directory.")
        pd.testing.assert_frame_equal(
            pd.read_csv(out / "scores.csv"), scores, check_dtype=False, rtol=1e-6, atol=1e-9
        )
        print("Verified frozen validation scores and selected equations.")
        return
    scores.to_csv(out / "scores.csv", index=False)
    curves.to_csv(out / "curves.csv", index=False)
    pd.DataFrame(equations).to_csv(out / "equations.csv", index=False)
    (out / "selected.json").write_text(json.dumps(systems, indent=2) + "\n")
    plot(curves, systems, out)
    report(scores, systems, out)
    print(scores.to_string(index=False))
