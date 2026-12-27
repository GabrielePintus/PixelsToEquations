from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import compare_dysib

    return compare_dysib


def test_forecast_does_not_cross_training_video_boundaries(comparison):
    t = torch.arange(128, dtype=torch.float64)
    series = torch.stack([t, 1000 + t])[:, :, None]
    initial = torch.tensor([[[8.0]], [[1008.0]]], dtype=torch.float64)[:, 0]
    q = comparison.affine_forecast(series, initial)
    torch.testing.assert_close(q[:, 0], initial + 4)
    torch.testing.assert_close(q[:, -1], initial + 116)


def test_dysib_rollout_adds_deltas_once_and_starts_at_current_posterior(comparison):
    model = SimpleNamespace(
        delta_decoder=lambda q: (torch.ones_like(q), torch.full_like(q, -1000.0))
    )
    states = torch.tensor([[2.0, 4.0], [5.0, 7.0]])
    for n in (0, 40):
        forecasts = comparison.dysib_forecast(model, states, n)
        torch.testing.assert_close(forecasts[:, 0], states + 1)
        torch.testing.assert_close(forecasts[:, -1], states + 29)


def test_observed_targets_are_temporally_aligned(comparison):
    video = torch.arange(128).reshape(1, -1, 1)
    for context in (1, 2, 3):
        q = comparison.encode_dysib(lambda z: z[:, -1], video, context)
        assert torch.equal(q, video[:, 8:])
        idx = comparison.window_indices(1, 120, skip=4, horizon=29)
        assert q[idx][:, 0, 0].tolist() == [8, 9, 10, 11]
        assert q[idx][:, -1, 0].tolist() == [124, 125, 126, 127]


def test_observable_scores_retain_nonfinite_horizons(comparison):
    truth = torch.arange(24.0).reshape(4, 3, 2)
    prediction = truth.clone()
    prediction[1, -1, 1] = torch.inf
    scores = comparison.scores(prediction, truth)
    assert scores[:-1].eq(1).all()
    assert scores[-1, 0] == 1
    assert torch.isnan(scores[-1, 1])


def test_common_readout_fits_only_training_pairs(comparison):
    train = torch.linspace(-1, 1, 100).view(2, 50, 1)
    y = torch.cat((train * 2 + 10, train - 1), dim=-1).flatten(0, 1).double()
    for nonlinear in (False, True):
        decode = comparison.readout(train, y, nonlinear)
        torch.testing.assert_close(decode(train), y.view(2, 50, 2), atol=1e-3, rtol=0)
