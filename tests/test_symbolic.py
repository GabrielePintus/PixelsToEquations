import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_symbolic_windows_match_reducer_validation_starts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.symbolic import window_indices

    q = np.arange(2 * 124).reshape(2, 124)
    rows = q[window_indices(2, 124)]
    assert rows.shape == (8, 31)
    np.testing.assert_array_equal(rows[:, 0], [0, 1, 2, 3, 124, 125, 126, 127])
    np.testing.assert_array_equal(rows[:, -1], rows[:, 0] + 120)
    assert np.all(np.diff(rows, axis=1) == 4)


def test_symbolic_objectives_are_independent(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.symbolic import objective, template

    q = np.random.default_rng(42).standard_normal((12, 31, 2))
    x, y, _ = objective(q, None, "direct")
    np.testing.assert_array_equal(x, q[:, 0])
    np.testing.assert_array_equal(y, q[:, 1:])
    model = SimpleNamespace(predictor=lambda x: torch.full_like(x, 0.25))
    x, y, guess = objective(q, model, "distill")
    np.testing.assert_array_equal(x, q[:, :-1].reshape(-1, 2))
    assert y.shape == (360, 1, 2)
    assert np.all(y == 0.25)
    np.testing.assert_allclose(guess[:, -1], 0.25)
    _, columns, direct = template(2, 30, "direct")
    assert len(columns) == 62
    assert direct.count("q0 + d0(q0, q1)") == 30
    _, columns, distilled = template(2, 1, "distill")
    assert len(columns) == 4
    assert "q0 + d0" not in distilled


def test_symbolic_replay_adds_residual_once_and_updates_simultaneously(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.rollout import parse_increments, rollout

    _, delta = parse_increments("d0 = #2; d1 = -1.0 * #1", 2)
    q = np.array([[1.0, 2.0], [3.0, 4.0]])
    pred = rollout(delta, q, 2)
    np.testing.assert_allclose(pred, [[[3, 1], [4, -2]], [[7, 1], [8, -6]]])


def test_direct_search_caches_only_matching_observations(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.symbolic import fit_frontier

    calls = []

    class Search:
        def __init__(self, **kwargs):
            pass

        def fit(self, matrix, targets, variable_names):
            calls.append(matrix)
            self.equations_ = pd.DataFrame(
                [{"complexity": 2, "loss": 0.125, "equation": "d0 = #1; d1 = #2"}]
            )

    stub = SimpleNamespace(PySRRegressor=Search, TemplateExpressionSpec=dict)
    monkeypatch.setitem(sys.modules, "pysr", stub)
    q = np.random.default_rng(42).standard_normal((12, 31, 2))
    settings = {"run": "affine", "folder": tmp_path, "seed": 0}
    fitted = fit_frontier(q, **settings)
    pd.testing.assert_frame_equal(fit_frontier(q, **settings), fitted)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], q.reshape(len(q), -1))
    q[0, -1, 0] += 1
    with pytest.raises(ValueError, match="Search inputs changed"):
        fit_frontier(q, **settings)
    fit_frontier(q, refit=True, **settings)
    assert len(calls) == 2


def test_unified_sweep_keeps_all_four_starts_at_29_steps(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.symbolic import window_indices

    frames = np.tile(np.arange(8, 128), (2, 1))
    idx = window_indices(*frames.shape, skip=4, horizon=29)
    np.testing.assert_array_equal(frames[idx][:, 0], np.tile([8, 9, 10, 11], 2))
    np.testing.assert_array_equal(frames[idx][:, -1], np.tile([124, 125, 126, 127], 2))
    with pytest.raises(ValueError):
        window_indices(*frames.shape, skip=4, horizon=30)


def test_discovery_uses_selected_run_and_refuses_mismatched_metadata(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from discover import selected_runs

    selection = tmp_path / "selection.csv"
    selection.write_text("system,context,width,seed,run\nsample,3,2,1,0001\n")
    folder = tmp_path / "q2/sample-ctx3-q2-seed1/0001"
    folder.mkdir(parents=True)
    config = folder / "config.yaml"
    config.write_text(
        "seed_everything: 1\nmodel: {predictor: linear, latent_dim: 2}\ndata: {context_frames: 3}\n"
    )
    assert selected_runs(selection, tmp_path) == {"sample": folder}
    config.write_text(config.read_text().replace("linear", "mlp"))
    with pytest.raises(ValueError, match="disagree"):
        selected_runs(selection, tmp_path)


def test_direct_selection_replays_actual_horizon_without_refitting(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery import report

    obs = np.tile(np.arange(30)[None, :, None], (4, 1, 2)).astype(float)
    with pytest.raises(FileNotFoundError):
        report.candidates(obs, tmp_path, tmp_path, [0])

    def frontier(train, *, run, folder, seed, cache_only):
        assert cache_only
        step = 0 if seed == 0 else 1
        return pd.DataFrame(
            [
                {
                    "loss": 0.0 if step else np.mean(np.arange(1, 30) ** 2),
                    "complexity": 3 if seed == 1 else 2,
                    "equation": f"d0 = {step}; d1 = {step}",
                }
            ]
        )

    monkeypatch.setattr(report, "fit_frontier", frontier)
    best, maps = report.candidates(obs, tmp_path, tmp_path, [0, 1, 2])
    assert best == 2 and len(maps) == 3
    obs[:, -1] += 1
    with pytest.raises(AssertionError):
        report.candidates(obs, tmp_path, tmp_path, [2])


@pytest.mark.parametrize("sine_first", [True, False])
def test_direct_sine_centering_is_coordinate_independent(monkeypatch, sine_first):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.report import center_phases, display_equation
    from pixels_to_equations.discovery.rollout import parse_increments, rollout

    parts = ["-sin(0.123456789 * (#1 - 1) + 0.2 * #2)", "0.1 * #2"]
    if not sine_first:
        parts.reverse()
    expr, fn = parse_increments(f"d0 = {parts[0]}; d1 = {parts[1]}", 2)
    x = np.random.default_rng(42).standard_normal((12, 2))
    centered = center_phases(expr, x, rollout(fn, x, 29))
    np.testing.assert_allclose(centered["center"], [1, 0], atol=1e-14)
    assert centered["max_rollout_difference"] < 1e-11
    sine = expr[0 if sine_first else 1]
    assert "0.123457" in display_equation(sine)
    assert "0.123456789" in str(sine)


def test_centering_declines_nonlinear_phase_or_singular_system(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.report import center_phases
    from pixels_to_equations.discovery.rollout import parse_increments, rollout

    x = np.ones((5, 2))
    for eq in ["d0 = sin(#1 * #2); d1 = #1", "d0 = sin(#1); d1 = #1"]:
        expr, fn = parse_increments(eq, 2)
        assert center_phases(expr, x, rollout(fn, x, 3)) is None


def test_only_two_frame_context_groups_distinct_real_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import sympy as sp

    from pixels_to_equations.discovery.report import affine_spectrum, modal_result

    a, b, c, d = sp.symbols("q0:4")
    updates = [a / 2 + 1, b / 4, -d, c]
    spectrum = affine_spectrum(updates)
    np.testing.assert_allclose(spectrum, [[0, -1], [0, 1], [0.25, 0], [0.5, 0]])
    assert not modal_result(updates, None, None)["available"]
    for context in (1, 3):
        assert not modal_result(updates, None, None, context=context)["available"]
    initial = np.array([[0.4, -0.6, 0.25, 1.0]])
    forecast = np.array([[[1.2, -0.15, -1.0, 0.25], [1.6, -0.0375, -0.25, -1.0]]])
    paired = modal_result(updates, initial, forecast, context=2)
    assert paired["available"] and len(paired["updates"]) == 2
    assert paired["max_rollout_difference"] < 1e-12
    assert affine_spectrum([sp.sin(a)]) is None
