import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from pixels_to_equations.data.dysib import DySIBData, WindowPairs
from pixels_to_equations.models.dysib import DySIB, reference_model

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs/dependencies/dysib"


@pytest.mark.parametrize("context", [1, 2, 3])
@pytest.mark.parametrize("disjoint", [False, True])
def test_matched_histories_and_temporal_targets(context, disjoint):
    frames = torch.arange(256).reshape(2, 128, 1)
    pairs = WindowPairs(frames, context, 4, 3, disjoint)
    assert pairs.starts == 108
    shift = 4 * (context if disjoint else 1)
    ids = [0, 107, 108, 215]
    batch = torch.stack(pairs.__getitems__(ids))
    assert torch.equal(batch, torch.stack([pairs[i] for i in ids]))
    assert batch[:, 0, -1, 0].tolist() == [8, 115, 136, 243]
    assert torch.all(batch[:, 1] - batch[:, 0] == shift)
    assert torch.all(batch.diff(dim=2) == 4)
    if disjoint:
        assert torch.all(batch[:, 1, 0] > batch[:, 0, -1])


def test_dysib_data_uses_matching_validation_samples_and_checks_families(tmp_path):
    meta = {"splits": ["train", "test", "val"], "config": {"replicas": 1, "steps": 32}}
    (tmp_path / "metadata.json").write_text(json.dumps({"dataset": meta, "mode": "L", "size": 1}))
    pixels = torch.arange(32, dtype=torch.uint8).view(1, 32, 1)
    for i, split in [(0, "train"), (2, "val")]:
        save_file(
            {"pixels": pixels, "video_id": torch.tensor([i])}, tmp_path / f"{split}.safetensors"
        )
    data = DySIBData(str(tmp_path), batch_size=4, validation_batches=2)
    data.setup("fit")
    validation = torch.cat(list(data.val_dataloader()))
    assert validation.shape == (8, 2, 2, 1)
    assert torch.equal(validation[:, 0, 1], validation[:, 1, 0])
    data.setup("fit")
    assert torch.equal(torch.cat(list(data.val_dataloader())), validation)
    save_file({"pixels": pixels, "video_id": torch.tensor([1])}, tmp_path / "val.safetensors")
    with pytest.raises(ValueError, match="trajectory ids"):
        data.setup("fit")


def test_sweep_has_unique_cells_and_expected_sizes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from sweep_dysib import cells

    for plan, size in [("diagnostic", 2), ("pilot", 9), ("conditional", 12), ("grid", 24)]:
        assert len(cells(plan)) == len(set(cells(plan))) == size
    assert set(cells("conditional")) <= set(cells("grid"))


def test_reject_modified_reference(tmp_path):
    (tmp_path / "models.py").write_text("raise RuntimeError('should never execute')")
    with pytest.raises(ValueError, match="Unexpected DySIB source"):
        reference_model(tmp_path)


@pytest.mark.skipif(
    not (REFERENCE / "models.py").exists(), reason="External DySIB checkout is optional"
)
def test_matches_upstream_loss_and_repeats_validation_without_changing_training_rng(monkeypatch):
    m = DySIB(str(REFERENCE), input_dim=9, context_frames=2, latent_dim=3)
    batch = torch.randint(0, 256, (8, 2, 2, 9), dtype=torch.uint8)
    monkeypatch.setattr(m, "log_dict", lambda *a, **k: None)
    state = torch.get_rng_state()
    obs = m.validation_step(batch, 0)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(m.validation_step(batch, 0), obs)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(12400)
        expected = m.network(batch[:, 0].float() / 255, batch[:, 1].float() / 255)[0]
    torch.testing.assert_close(obs, expected)
    assert torch.isfinite(obs)
    obs.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    torch.testing.assert_close(m(batch[:, 0]), m.network.encoder(batch[:, 0].float() / 255)[0])


def test_report_rejects_mismatched_negatives_and_duplicate_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_dysib import collect

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "metadata.json").write_text(
        json.dumps({"dataset": {"config": {}}, "size": 28, "mode": "L"})
    )
    root = tmp_path / "pilot"
    params = {
        "cache": str(cache),
        "context_frames": 2,
        "max_context_frames": 3,
        "frame_skip": 4,
        "batch_size": 128,
        "validation_batches": 8,
        "disjoint": False,
    }
    cfg = {
        "seed_everything": 0,
        "model": {"latent_dim": 2, "lr": 1e-4, "gamma": 0.01},
        "data": params,
    }
    for seed in range(2):
        run = root / "cell" / str(seed)
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints/last.ckpt").touch()
        (run / "validation.csv").write_text(f"steps,final_mi_bits,best_mi_bits\n10,{seed + 1},3\n")
        cfg["seed_everything"] = seed
        (run / "config.yaml").write_text(json.dumps(cfg))
    scores, stats = collect([root])
    assert len(scores) == 2 and stats.iloc[0]["mean"] == 1.5
    with pytest.raises(ValueError, match="Duplicate"):
        collect([root, root])
    params["batch_size"] = 64
    (run / "config.yaml").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="batch_size"):
        collect([root])


def test_overlap_control_shuffles_only_the_unseen_target(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_dysib_overlap import permute_new_frame

    frames = torch.arange(5 * 32).view(5, 32, 1)
    pairs = WindowPairs(frames, 3, 4, 3, False)
    batch = torch.stack(pairs.__getitems__([i * pairs.starts for i in range(5)]))
    control = permute_new_frame(batch, 1)
    assert torch.equal(control[:, 0], batch[:, 0])
    assert torch.equal(control[:, 1, :-1], batch[:, 1, :-1])
    assert torch.equal(control[:, 1, -1], batch[:, 1, -1].roll(1, dims=0))
    assert torch.all(control[:, 1, -1] != batch[:, 1, -1])
