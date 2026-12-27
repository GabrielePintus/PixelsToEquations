import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pixels_to_equations.models import FEReg, MLPPredictor, SteinSoftBudget
from pixels_to_equations.models.jepa import JEPA


def test_joint_stein_gradient_matches_pairwise_formula():
    torch.manual_seed(0)
    z = torch.randn(4, 6, 3, requires_grad=True)
    x = z.detach().flatten(0, 1)
    diff = x[:, None] - x[None, :]
    d2 = diff.square().sum(-1)
    h2 = d2[~torch.eye(len(x), dtype=torch.bool)].median()
    k = (-d2 / (2 * h2)).exp()
    score = torch.linalg.solve(k + 0.1 * torch.eye(len(x)), -(k[:, :, None] * diff).sum(1) / h2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = FEReg()(z)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(stats["bandwidth"], h2.sqrt())
    loss.backward()
    torch.testing.assert_close(stats["gradient_norm"], z.grad.norm())
    torch.testing.assert_close(z.grad.flatten(0, 1), (x + score) / len(x), atol=1e-5, rtol=1e-4)


def test_collapsed_batch_is_finite():
    z = torch.ones(128, 6, 16, requires_grad=True)
    loss, _ = FEReg()(z)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_predictor_recurses_and_target_gradients_flow():
    predictor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(predictor.weight, 2)
    model = JEPA(nn.Identity(), predictor, FEReg())
    inputs = torch.full((1, 4, 1), 255.0, requires_grad=True)
    z, pred = model(inputs)
    torch.testing.assert_close(pred.flatten(), torch.tensor([2.0, 4.0, 8.0]))
    (pred - z[:, 1:]).square().mean().backward()
    assert (inputs.grad != 0).all()


@pytest.mark.parametrize("last", [8, 20])
def test_predictor_tracks_current_encoder_lr(last):
    model = JEPA(nn.Linear(2, 2), nn.Linear(2, 2), FEReg(), decay_start_fraction=0.5)
    model.trainer = SimpleNamespace(max_steps=last + 1)
    config = model.configure_optimizers()
    opt = config["optimizer"]
    scheduler = config["lr_scheduler"]["scheduler"]
    rates = []
    for step in range(last + 1):
        enc, pred = [g["lr"] for g in opt.param_groups]
        assert pred == pytest.approx(enc * step / last)
        rates.append(enc)
        opt.step()
        scheduler.step()
    assert rates[last // 2] == pytest.approx(5e-4)
    assert rates[3 * last // 4] == pytest.approx((5e-4 + 1e-5) / 2)
    assert rates[-1] == pytest.approx(1e-5)


def test_custom_predictor_ratio_and_plateau():
    model = JEPA(
        nn.Linear(2, 2),
        nn.Linear(2, 2),
        FEReg(),
        predictor_lr_ratio_start=0.2,
        predictor_lr_ratio_end=0.8,
        predictor_lr_warmup_fraction=0.25,
    )
    model.trainer = SimpleNamespace(max_steps=9)
    assert [model.predictor_ratio(i) for i in range(4)] == pytest.approx([0.2, 0.5, 0.8, 0.8])
    model.hparams.predictor_lr_warmup_fraction = 0
    assert model.predictor_ratio(0) == 0.8


@pytest.mark.parametrize("key", ["decay_start_fraction", "predictor_lr_warmup_fraction"])
def test_schedule_rejects_whole_percentages(key):
    with pytest.raises(ValueError, match="between 0 and 1"):
        JEPA(nn.Identity(), nn.Identity(), FEReg(), **{key: 50.0})


def test_stein_soft_budget_matches_per_time_scores_and_trace():
    torch.manual_seed(7)
    z = torch.randn(8, 6, 4, requires_grad=True)
    reference = FEReg()
    score = torch.stack([reference.estimate_score(frame)[0] for frame in z.unbind(1)], dim=1)
    trace = (z - z.mean(0)).square().sum(-1).mean()
    expected = 0.008 * (score * z).mean() + 0.01 * ((trace + 1e-8) / 4).log().square()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = SteinSoftBudget()(z)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(stats["trace"], trace)
    grad = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0])
    torch.testing.assert_close(grad.norm(), stats["gradient_norm"])


def test_soft_trace_budget_is_centered_and_zero_at_target():
    z = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]])
    regularizer = SteinSoftBudget(entropy_weight=0)
    for scale in (0.5, 1.0, 2.0):
        loss, stats = regularizer(scale * z + 12)
        assert stats["trace"] == pytest.approx(2 * scale**2)
        assert loss == pytest.approx(0.01 * math.log(scale**2) ** 2)


def test_two_phase_schedule_and_boundary():
    model = JEPA(
        nn.Linear(2, 2),
        nn.Linear(2, 2),
        FEReg(),
        exploitation_regularizer=SteinSoftBudget(),
        exploration_fraction=0.4,
        decay_start_fraction=0,
        final_lr=5e-5,
    )
    model.trainer = SimpleNamespace(max_steps=20000)
    config = model.configure_optimizers()
    opt = config["optimizer"]
    sched = config["lr_scheduler"]["scheduler"]
    for step, lr, ratio in [
        (0, 5e-4, 0),
        (7999, 5e-5, 1),
        (8000, 1e-4, 1),
        (19999, 1e-5, 1),
        (20000, 1e-5, 1),
    ]:
        assert model.is_exploiting(step) == (step >= 8000)
        rates = [
            group["initial_lr"] * fn(step)
            for group, fn in zip(opt.param_groups, sched.lr_lambdas, strict=True)
        ]
        assert rates == pytest.approx([lr, lr * ratio])
    assert model.predictor_ratio(4000) == pytest.approx(4000 / 7999)
    assert sched.lr_lambdas[0](11000) * 5e-4 == pytest.approx(
        1e-5 + 9e-5 * (1 + math.cos(math.pi * 3000 / 11999)) / 2
    )


@pytest.mark.parametrize("k", [2, 3])
def test_predictor_slides_over_predictions_only(k):
    predictor = MLPPredictor(2, [], history_size=k, output_std=0)
    with torch.no_grad():
        predictor.network[0].bias.fill_(0.25)
    model = JEPA(nn.Identity(), predictor, FEReg())
    inputs = []
    predictor.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    clips = torch.arange((k + 5) * 2).reshape(1, k + 5, 2).float().requires_grad_()
    z, pred = model(clips)
    expected = z[:, k - 1 : k] + 0.25 * torch.arange(1, 6)[None, :, None]
    torch.testing.assert_close(pred, expected)
    sequence = torch.cat((z[:, :k], expected), 1)
    for i in range(5):
        torch.testing.assert_close(inputs[i], sequence[:, i : i + k].flatten(1))
    model.on_validation_epoch_start()
    model.validation_step(clips, 0)
    torch.testing.assert_close(model.targets[0], z[:, k:])
    torch.testing.assert_close(model.persistence[0], (z[:, k - 1 : k] - z[:, k:]).square().mean(-1))
    pred[:, -1].sum().backward()
    assert clips.grad[:, k - 1].abs().sum() > 0
    assert clips.grad[:, k:].count_nonzero() == 0
