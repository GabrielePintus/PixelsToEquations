"""Release regressions that need neither a GPU, Julia, nor private training runs."""

import json
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from pixels_to_equations.artifacts import same_dataset
from pixels_to_equations.data.datamodule import VideoData
from pixels_to_equations.discovery.symbolic import window_indices
from pixels_to_equations.evaluation.reduction import ReductionDiagnostics
from pixels_to_equations.experiments import Experiment
from pixels_to_equations.interpretability.motion import centroid, position_basis, shift
from pixels_to_equations.interpretability.particles import edits
from pixels_to_equations.models.reduction import PredictiveAutoencoder

ROOT = Path(__file__).resolve().parents[1]


def test_stein_loader_keeps_every_non_singleton_batch():
    data = VideoData("unused", batch_size=4, num_workers=0)
    for count, train_sizes, val_sizes in [
        (9, [4, 4], [4, 4, 1]),
        (10, [4, 4, 2], [4, 4, 2]),
        (2, [2], [2]),
    ]:
        samples = torch.arange(count)
        assert [len(x) for x in data.loader(samples, True)] == train_sizes
        assert [len(x) for x in data.loader(samples, False)] == val_sizes
    with pytest.raises(ValueError, match="two clips"):
        data.loader(torch.arange(1), True)


def test_one_dimensional_diagnostics(monkeypatch):
    x = torch.randn(32, 4)
    data = SimpleNamespace(pairs={"train": x, "val": x})
    trainer = SimpleNamespace(datamodule=data, sanity_checking=False)
    model = PredictiveAutoencoder(input_dim=4, latent_dim=1)
    diag = ReductionDiagnostics(twonn_samples=0)
    monkeypatch.setattr(diag, "probe", lambda *args: {})
    results = {}
    monkeypatch.setattr(model, "log_dict", results.update)
    with torch.inference_mode():
        diag.on_fit_start(trainer, model)
        diag.on_validation_epoch_end(trainer, model)
    assert results["latent/covariance_rank"] == 1


def test_window_budget_uses_available_starts_without_replacement():
    video, times = window_indices(3, 120, 4096, skip=4, horizon=29)
    assert len(set(zip(video.ravel(), times[:, 0], strict=True))) == len(video) == 12
    with pytest.raises(ValueError, match="positive"):
        window_indices(3, 120, 0, skip=4, horizon=29)


def test_local_experiment_can_use_an_arbitrary_cache(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from sweep_reduction import commands

    config = tmp_path / "paths.yaml"
    config.write_text(
        json.dumps(
            {
                "caches": {"lotka_volterra": "new/cache"},
                "reducers": "my/reducers",
                "evaluation": "my/eval",
            }
        )
    )
    experiment = Experiment.load(config)
    runs = list(commands("affine", 2, [0], experiment.reducers, experiment.caches))
    assert len(runs) == 3
    for cmd in runs:
        assert cmd[cmd.index("--data.cache") + 1] == "new/cache"
        assert cmd[cmd.index("--trainer.default_root_dir") + 1].startswith("my/reducers/")
    (tmp_path / "config.yaml").write_text("data: {cache: old}")
    with pytest.raises(ValueError, match="cache"):
        experiment.check_run("lotka_volterra", tmp_path)


def test_relocation_preserves_dataset_identity_but_seed_changes_do_not():
    a = {"config": {"output": "a", "workers": 4, "seed": 0}, "splits": ["train"]}
    b = {"config": {"output": "b", "workers": 16, "seed": 0}, "splits": ["train"]}
    assert same_dataset(a, b)
    b["config"]["seed"] = 1
    assert not same_dataset(a, b)


def test_interventions_recover_shift_axes_and_preserve_dot_mass():
    image = np.full((1, 20, 20, 3), 255, np.uint8)
    image[0, 10, 10] = [20, 80, 240]
    moved = shift(image, [[1, -1]])
    x = centroid(np.stack((image, moved), axis=1))
    np.testing.assert_allclose(x[:, 1] - x[:, 0], [[1, -1]])
    _, basis = position_basis(np.eye(4))
    np.testing.assert_array_equal(basis @ [3, 4, 1, 2], [2, 2, 3, 4])
    _, _, _, erased, relocated = edits(image, 42)
    assert erased[0].min() == 255 and relocated[0].sum() == image.sum()


def test_reference_end_to_end(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from verify_reference import replay

    replay(ROOT / "reference")


def test_dysib_keeps_final_weights_after_validation_declines(tmp_path):
    class DecreasingScore(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(()))

        def training_step(self, batch, batch_idx):
            return self.w.square()

        def validation_step(self, batch, batch_idx):
            self.log("val/mi_bits", float(3 - self.current_epoch), batch_size=1)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    config = yaml.safe_load((ROOT / "configs/benchmarks/dysib.yaml").read_text())
    callbacks = [
        L.pytorch.callbacks.ModelCheckpoint(dirpath=tmp_path, **c["init_args"])
        for c in config["trainer"]["callbacks"]
    ]
    trainer = L.Trainer(
        callbacks=callbacks,
        max_epochs=3,
        accelerator="cpu",
        num_sanity_val_steps=0,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )
    dl = DataLoader(torch.ones(2))
    trainer.fit(DecreasingScore(), dl, dl)
    assert torch.load(tmp_path / "best.ckpt", weights_only=True)["global_step"] == 2
    assert (
        torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"]
        == trainer.global_step
        == 6
    )
