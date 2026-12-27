import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pixels_to_equations.data.latent_pairs import LatentPairs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_holdout_uses_validation_timing_and_training_variance(tmp_path):
    cache = tmp_path / "latents/last"
    cache.mkdir(parents=True)
    splits = ["train", "val", "test"]
    metadata = {
        "context_frames": 1,
        "dataset": {"config": {"steps": 12, "replicas": 1}, "splits": splits},
        "shapes": {split: [1, 12, 1] for split in splits},
    }
    (cache / "metadata.json").write_text(json.dumps(metadata))
    frames = torch.arange(12)
    data = LatentPairs(str(cache), frame_skip=2, horizon=1, eval_horizon=4)
    for i, split in enumerate(splits):
        batch = {
            "latents": frames.view(1, 12, 1).float() * (i + 1),
            "family_id": torch.tensor([i]),
            "frame_id": frames,
        }
        save_file(batch, cache / f"{split}.safetensors")
        if split == "val":
            data.setup("fit")  # Test cache does not exist yet.
            assert set(data.windows) == {"train", "val"}
            validation = data.windows["val"][0]
            (cache / "val.safetensors").unlink()
    data.setup("test")
    assert set(data.windows) == {"train", "test"}
    assert data.frame_variance == pytest.approx(frames.float().var(correction=0).item())
    assert len(data.windows["test"]) == 2
    torch.testing.assert_close(data.windows["test"][0] / 3, validation / 2)
    assert data.windows["test"][1][:, -1].tolist() == [9, 15, 21, 27, 33]


def test_bootstrap_keeps_starts_and_forecasts_paired(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.holdout import paired_endpoint_intervals

    rng = np.random.default_rng(7)
    observed, forecast = rng.normal(size=(2, 30, 2))
    ids = np.arange(len(observed))
    intervals = paired_endpoint_intervals(observed, forecast, forecast, ids)
    repeated = paired_endpoint_intervals(
        *(np.repeat(a, 4, axis=0) for a in (observed, forecast, forecast, ids))
    )
    np.testing.assert_allclose(intervals, repeated)
    np.testing.assert_array_equal(intervals[2], [0, 0])


def test_freeze_rejects_modified_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pixels_to_equations.discovery.holdout import freeze

    out = tmp_path / "symbolic"
    out.mkdir()
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    checkpoint = run / "checkpoints/best.ckpt"
    checkpoint.write_bytes(b"selected")
    for path in [
        "selection.csv",
        "symbolic/scores.csv",
        "metadata.json",
        "train.safetensors",
        "val.safetensors",
        "test.safetensors",
    ]:
        (tmp_path / path).touch()
    data = {"cache": str(tmp_path), "context_frames": 1, "frame_skip": 4, "eval_horizon": 29}
    (run / "config.yaml").write_text(json.dumps({"data": data, "model": {"latent_dim": 2}}))
    info = {"run": str(run), "context": 1, "skip": 4, "width": 2, "horizon": 29}
    (out / "selected.json").write_text(json.dumps({"example": info}))
    runs = {"example": run}
    assert freeze(runs, out) == freeze(runs, out)
    for split in ("val", "test"):
        path = tmp_path / f"{split}.safetensors"
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Checksum mismatch"):
            freeze(runs, out)
        path.write_bytes(b"")
    checkpoint.write_bytes(b"other")
    with pytest.raises(ValueError, match="Inputs changed"):
        freeze(runs, out)
