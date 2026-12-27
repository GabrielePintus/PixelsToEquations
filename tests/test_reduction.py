from itertools import product

import pytest
import torch

from pixels_to_equations.data.latent_pairs import PairWindows, pair_frames
from pixels_to_equations.models.reduction import PredictiveAutoencoder, whitening_loss


def test_overlapping_pairs_respect_endpoints_and_video_boundaries():
    frames = torch.arange(256).reshape(2, 128, 1)
    pairs = pair_frames(frames, skip=4)
    windows = PairWindows(pairs, skip=4, horizon=16)
    assert len(windows) == 120
    assert windows[0][:2].tolist() == [[0, 4], [4, 8]]
    assert windows[0][-1].tolist() == [64, 68]
    assert windows[59][-1].tolist() == [123, 127]
    assert windows[60][0].tolist() == [128, 132]
    with pytest.raises(ValueError):
        PairWindows(pairs, skip=4, horizon=31)


@pytest.mark.parametrize(("encoder", "predictor"), list(product(["linear", "mlp"], repeat=2)))
def test_autonomous_reduction(encoder, predictor):
    model = PredictiveAutoencoder(encoder=encoder, predictor=predictor)
    batch = torch.randn(8, 17, 32)
    q = model(batch)
    assert q.shape == (8, 17, 4)
    prediction = model.rollout(q[:, 0], 16)
    assert prediction.shape == (8, 16, 4)
    torch.testing.assert_close(
        prediction[:, 1], prediction[:, 0] + model.predictor(prediction[:, 0])
    )
    metrics = model.losses(batch)
    expected = (model.decoder(prediction) - batch[:, 1:]).square().mean()
    torch.testing.assert_close(metrics["future_mse"], expected)
    metrics["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_full_rank_conditioning_survives_reload():
    torch.manual_seed(42)
    train = torch.randn(512, 32) * torch.logspace(-2, 1, 32)
    model = PredictiveAutoencoder()
    model.fit_transform(train)
    whitened = (train - model.center) @ model.transform
    assert whitening_loss(whitened[None]) < 1e-6
    other = PredictiveAutoencoder()
    other.load_state_dict(model.state_dict())
    x = torch.randn(12, 32)
    torch.testing.assert_close(other(x), model(x))
    torch.testing.assert_close(model(x.mean(0)), model(x).mean(0), atol=1e-5, rtol=1e-5)


def test_matched_histories_same_forecast_targets():
    from pixels_to_equations.data.latent_pairs import matched_histories

    z = torch.arange(256).reshape(2, 128, 1)
    single, pair = [PairWindows(matched_histories(z, 4, c), 4, 30) for c in (1, 2)]
    assert len(single) == len(pair) == 8
    for i in range(len(single)):
        torch.testing.assert_close(single[i], pair[i][:, 1:])
    assert single[0][0].item() == 4
    assert pair[3][-1].tolist() == [123, 127]


@pytest.mark.parametrize("context", [1, 2])
def test_unified_reconstruction_and_new_frame_scoring(context):
    model = PredictiveAutoencoder(
        encoder="mlp", predictor="mlp", input_dim=context * 3, latent_dim=1
    )
    x = torch.randn(5, 17, context * 3)
    q = model(x)
    pred = model.rollout(q[:, 0], 16)
    decoded = model.decoder(torch.cat([q[:, :1], pred], dim=1))
    metrics = model.losses(x, frame_dim=3)
    rec = (decoded - x).square().mean()
    torch.testing.assert_close(metrics["reconstruction_mse"], rec)
    torch.testing.assert_close(
        metrics["forecast_mse"], (decoded[:, 1:, -3:] - x[:, 1:, -3:]).square().mean()
    )
    torch.testing.assert_close(
        metrics["loss"], rec + (pred - q[:, 1:]).square().mean() + whitening_loss(q)
    )
    metrics["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_legacy_reconstruction_for_original_checkpoint_configs():
    model = PredictiveAutoencoder(future_weight=1.0)
    x = torch.randn(3, 5, 32)
    metrics = model.losses(x)
    expected = (model.decoder(model(x)) - x).square().mean()
    torch.testing.assert_close(metrics["reconstruction_mse"], expected)
    torch.testing.assert_close(
        metrics["loss"],
        expected + metrics["future_mse"] + metrics["prediction_mse"] + metrics["whitening"],
    )


def test_predictive_dimension_uses_smallest_eligible_width_and_matched_draws():
    import numpy as np

    from pixels_to_equations.evaluation.sufficiency import predictive_dimension, selection_stability

    scores = np.array([0.6, 0.108, 0.12, 0.10])
    assert predictive_dimension(scores) == 2
    assert predictive_dimension(scores, 0.005) == 4
    with pytest.raises(ValueError):
        predictive_dimension([0.1, np.nan])
    # The same nuisance error in every width cancels with paired resampling.
    errors = scores[:, None, None] + np.arange(30).reshape(1, 3, 10)
    np.testing.assert_array_equal(selection_stability(errors), [0, 1, 0, 0])


def test_reducer_weight_decay_covers_all_parameters():
    model = PredictiveAutoencoder(
        encoder="mlp", predictor="mlp", weight_decay=1e-4, predictor_weight_decay=0.01
    )
    groups = model.configure_optimizers().param_groups
    assert [g["weight_decay"] for g in groups] == [1e-4, 0.01]
    assert set(groups[1]["params"]) == set(model.predictor.parameters())
    assert set(groups[0]["params"]) == set(model.encoder.parameters()) | set(
        model.decoder.parameters()
    )
    old = PredictiveAutoencoder().configure_optimizers()
    assert len(old.param_groups) == 1 and old.param_groups[0]["weight_decay"] == 0.0


def test_affine_diagnostic_matches_linear_predictor_rollout():
    from pixels_to_equations.evaluation.reduction import affine_rollout

    model = PredictiveAutoencoder(predictor="linear").double()
    train, initial = torch.randn(128, 4, dtype=torch.double), torch.randn(10, 4, dtype=torch.double)
    with torch.no_grad():
        model.predictor[0].bias.fill_(0.01)
        actual = affine_rollout(train, model.predictor(train), initial, 30)
        torch.testing.assert_close(actual, model.rollout(initial, 30))


def test_predictor_ablation_grid(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from ablate_reduction import GRID, commands

    assert len(GRID) == 8
    names = set()
    for task in range(10):
        for seed, cmd in enumerate(commands(task, tmp_path, 1e-4, 1e-4, range(3))):
            args = dict(zip(cmd[1::2], cmd[2::2], strict=True))
            width = 2 if task in (0, 1, 2, 3, 8) else 4
            assert args["--data.context_frames"] == str(width // 2)
            assert args["--model.latent_dim"] == str(width)
            assert args["--data.seed"] == args["--seed_everything"] == str(seed)
            if task in (0, 4):
                assert args["--model.predictor"] == "linear"
            else:
                assert args["--model.predictor"] == "mlp"
                expected = 32 if task >= 8 else width * (1, 2, 4)[task % 4 - 1]
                assert int(args["--model.predictor_dim"]) == expected
            names.add(args["--trainer.logger.init_args.name"])
    assert len(names) == 30
    with pytest.raises(ValueError):
        list(commands(0, tmp_path, 1e-4, 0.0, [0]))


def test_predictor_metrics_distinguish_affine_agreement_from_accuracy():
    from pixels_to_equations.evaluation.reduction import predictor_metrics

    observed = torch.tensor([[[-1.0], [-1.0]], [[1.0], [1.0]]])
    forecast = observed.clone()
    forecast[:, -1] += 1
    scores = predictor_metrics(forecast, forecast, observed)
    assert scores["val/predictor_mean_r2"] == 0.5
    assert scores["val/affine_endpoint_r2"] == 0
    assert scores["val/affine_vs_predictor_endpoint_r2"] == 1
