from pathlib import Path

import lance
import numpy as np
import pytest
import torch
import yaml
from lightning.pytorch.cli import instantiate_class

from pixels_to_equations.data.dataset import Clips
from pixels_to_equations.data.generation import generate
from pixels_to_equations.data.projectile_motion.rendering import BallRenderer
from pixels_to_equations.data.projectile_motion.simulation import ProjectileMotion
from pixels_to_equations.evaluation.diagnostics import linear_probe, physical_states
from pixels_to_equations.models.jepa import JEPA

CONFIG = Path(__file__).resolve().parents[1] / "configs/data/projectile_motion.yaml"


def test_free_flight():
    cfg = yaml.safe_load(CONFIG.read_text())
    system = ProjectileMotion(**cfg["system"])
    states = system.simulate(123, 5, cfg["steps"], cfg["fps"])
    np.testing.assert_array_equal(states, system.simulate(123, 5, cfg["steps"], cfg["fps"]))
    x, y, vx, vy = states.T
    dt = 1 / cfg["fps"]
    np.testing.assert_allclose(np.diff(x), vx[:-1] * dt)
    np.testing.assert_allclose(np.diff(y), (vy[:-1] + vy[1:]) * dt / 2)
    np.testing.assert_allclose(np.diff(vy), -system.gravity * dt)
    np.testing.assert_allclose(np.diff(vx), 0)
    assert vy[0] > 0 > vy[-1]
    assert np.all((states[:, :2] >= system.margin) & (states[:, :2] <= 1 - system.margin))
    with pytest.raises(ValueError, match="visible flight"):
        system.simulate(123, 5, 128, 1)


def test_ball_depends_only_on_position():
    renderer = BallRenderer(**yaml.safe_load(CONFIG.read_text())["renderer"])
    image = np.asarray(renderer.render([0.25, 0.75, 0.1, 0.2], None))
    other = np.asarray(renderer.render([0.25, 0.75, -0.1, -0.2], None))
    np.testing.assert_array_equal(image, other)
    rows, cols = np.where(image[:, :, 0] < 128)
    np.testing.assert_allclose([rows.mean(), cols.mean()], [28, 28], atol=0.6)
    assert np.all(image[0] == 255)


def test_projectile_dataset(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    root = tmp_path / "ball"
    generate(cfg | {"families": 8, "steps": 12, "workers": 2, "output": str(root)})
    clips = Clips(root, "train", context_frames=2, rollout_steps=5)
    spaced = Clips(root, "train", context_frames=2, frame_skip=4, rollout_steps=1)
    assert spaced.windows == 4
    np.testing.assert_array_equal(spaced.offsets, [[0, 4], [4, 8]])
    dense = Clips(root, "train", context_frames=2, frame_skip=4, rollout_steps=0)
    np.testing.assert_array_equal(dense.frame_ids, np.arange(4, 12))
    assert (spaced[3][1] == dense[7][0]).all()
    with pytest.raises(ValueError, match="Invalid temporal window"):
        Clips(root, "train", context_frames=2, frame_skip=4, rollout_steps=2)
    clip = clips[0]
    assert clip.shape == (6, 6, 112, 112)
    assert (clip[:-1, 3:] == clip[1:, :3]).all()
    states = lance.dataset(str(root / "states.lance"))
    names = ["x", "y", "vx", "vy"]
    assert states.schema.names == ["family_id", "frame_id", *names]
    labels = physical_states(
        states, 12, np.repeat(np.arange(8), 12), np.tile(np.arange(12), 8), names
    )
    np.testing.assert_allclose(
        labels[:12], ProjectileMotion(**cfg["system"]).simulate(0, 0, 12, 30)
    )
    scores = linear_probe(labels[:60], labels[:60], labels[60:], labels[60:], names)
    assert set(scores) == {f"probe/{key}_r2" for key in [*names, "mean"]}
    assert scores["probe/mean_r2"] == pytest.approx(1.0)


@pytest.mark.parametrize("variant", ["projectile_motion", "projectile_motion_diff"])
@torch.inference_mode()
def test_two_frame_encoder_single_state_predictor(variant):
    config = yaml.safe_load((CONFIG.parents[1] / "training" / f"{variant}.yaml").read_text())
    data, params = config["data"], config["model"]
    assert data["context_frames"] == params["encoder"]["init_args"]["context_frames"] == 2
    for key in ("encoder", "predictor", "regularizer", "exploitation_regularizer"):
        params[key] = instantiate_class((), params[key])
    model = JEPA(**params).eval()
    frames = []
    model.encoder.network[0].register_forward_pre_hook(lambda module, args: frames.append(args[0]))
    inputs = []
    model.predictor.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    clips = torch.randint(256, (2, data["rollout_steps"] + 1, 6, 112, 112), dtype=torch.uint8)
    states, predictions = model(clips)
    rgb = clips.flatten(0, 1).float() / 255
    expected = rgb
    if variant == "projectile_motion_diff":
        expected = torch.cat([rgb, rgb[:, 3:] - rgb[:, :3]], dim=1)
    torch.testing.assert_close(frames[0], expected)
    assert states.shape == (2, 6, 16)
    assert predictions.shape == (2, 5, 16)
    torch.testing.assert_close(
        torch.stack(inputs, 1), torch.cat([states[:, :1], predictions[:, :-1]], 1)
    )


@pytest.mark.parametrize("context", [2, 3])
@pytest.mark.parametrize("difference", [False, True])
def test_late_fusion_sliding_targets(context, difference):
    path = CONFIG.parents[1] / "training/projectile_motion_late_fusion.yaml"
    params = yaml.safe_load(path.read_text())["model"]
    params["encoder"]["init_args"].update(context_frames=context, feature_difference=difference)
    for key in ("encoder", "predictor", "regularizer", "exploitation_regularizer"):
        params[key] = instantiate_class((), params[key])
    model = JEPA(**params)
    encoder = model.encoder
    frames = torch.randint(256, (2, context + 5, 3, 112, 112), dtype=torch.uint8)
    clips = torch.stack([frames[:, i : i + context].flatten(1, 2) for i in range(6)], dim=1)
    calls = []
    hook = encoder.frame_encoder.register_forward_pre_hook(
        lambda _, args: calls.append(len(args[0]))
    )
    states, pred = model(clips)
    hook.remove()
    assert calls == [2 * (context + 5)]
    assert states.shape == (2, 6, 16) and pred.shape == (2, 5, 16)
    with torch.no_grad():
        independent = encoder(clips.flatten(0, 1).float() / 255).reshape_as(states)
        torch.testing.assert_close(states, independent)
        h = encoder.frame_encoder(frames[0, :context].float() / 255)
        parts = [h[-1]] + [h[i] - h[i - 1] for i in range(context - 1, 0, -1)]
        expected = torch.cat(parts) if difference else h.flatten()
        torch.testing.assert_close(states[0, 0], encoder.fusion(expected))
    (states[:, 1:] - pred).square().mean().backward()
    for module in (encoder.frame_encoder, encoder.fusion, model.predictor):
        grad = next(module.parameters()).grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
