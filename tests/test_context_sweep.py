from pathlib import Path

import numpy as np
import pytest
import torch

from pixels_to_equations.data.latent_pairs import PairWindows, matched_histories
from pixels_to_equations.evaluation.sufficiency import predictive_context_width

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_three_contexts_match_every_target_and_shift_one_stride():
    z = torch.arange(256).reshape(2, 128, 1)
    histories = [matched_histories(z, 4, k, max_context_frames=3) for k in (1, 2, 3)]
    for horizon, starts in [(16, 56), (29, 4)]:
        windows = [PairWindows(h, 4, horizon) for h in histories]
        assert all(w.starts == starts for w in windows)
        for i in range(starts * 2):
            single, pair, triple = (w[i] for w in windows)
            torch.testing.assert_close(single, triple[:, -1:])
            torch.testing.assert_close(pair, triple[:, -2:])
            torch.testing.assert_close(triple[:-1, 1:], triple[1:, :-1])
        assert windows[2][0][0].tolist() == [0, 4, 8]
        assert windows[2][starts - 1][-1].tolist() == [119, 123, 127]
        assert windows[2][starts][0].tolist() == [128, 132, 136]
    with pytest.raises(ValueError):
        PairWindows(histories[2], 4, 30)
    with pytest.raises(ValueError):
        matched_histories(z, 4, 3, max_context_frames=2)


def test_joint_choice_uses_one_cutoff_and_paired_draws():
    scores = np.array([[0.7, 0.4, 0.3], [0.115, 0.108, 0.106], [0.100, 0.102, 0.101]])
    # Shared offsets cancel in each resample. Context 2, width 1 would pass
    # a second tolerance relative to context 2, but fails the global threshold.
    grid = scores[:, :, None, None] + np.arange(30).reshape(1, 1, 3, 10)
    k, m, frequencies = predictive_context_width(grid)
    assert (k, m) == (2, 2)
    assert frequencies[1, 1] == frequencies.sum() == 1
    assert predictive_context_width(grid, 0.005)[:2] == (3, 1)
    grid[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        predictive_context_width(grid)


def test_joint_choice_freezes_shape_before_selecting_seed(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from evaluate_sweep import joint_selection

    grid = np.array([[[0.01, 0.9, 0.8]], [[0.10, 0.12, 0.08]]])[..., None]
    rows = [
        {"case": f"system-ctx{k + 1}", "width": 1, "seed": s, "run": f"{k}-{s}", "nmse": value}
        for (k, s), value in np.ndenumerate(grid[:, 0, :, 0])
    ]
    chosen = joint_selection("system", grid, rows)
    assert (chosen["context"], chosen["width"], chosen["seed"]) == (2, 1, 2)
    assert chosen["nmse"] == pytest.approx(0.10)


@pytest.mark.parametrize(("sweep", "predictor"), [("affine", "linear"), ("mlp", "mlp")])
def test_unified_grid(monkeypatch, tmp_path, sweep, predictor):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from sweep_reduction import SEEDS, WIDTHS, commands

    seen = set()
    for width in WIDTHS:
        for cmd in commands(sweep, width, SEEDS, tmp_path):
            args = dict(zip(cmd[1::2], cmd[2::2], strict=True))
            ctx = int(args["--data.context_frames"])
            assert int(args["--model.input_dim"]) == 16 * ctx
            assert args["--data.max_context_frames"] == "3"
            assert args["--data.eval_horizon"] == "29"
            assert args["--model.predictor"] == predictor
            assert float(args["--model.weight_decay"]) == 1e-4
            assert args["--data.seed"] == args["--seed_everything"]
            system = args["--trainer.logger.init_args.group"]
            assert system == Path(args["--data.cache"]).parts[1]
            seen.add((system, ctx, width, args["--seed_everything"]))
    assert len(seen) == 144
