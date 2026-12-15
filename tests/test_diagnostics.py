import numpy as np
import pytest
import torch

from pixels_to_equations.evaluation.diagnostics import (
    linear_probe,
    spectrum_metrics,
    twonn_dimension,
)


def test_rank_and_participation():
    metrics = spectrum_metrics(torch.tensor([0.0, 1.0, 1.0, 2.0]))
    assert metrics["latent/covariance_rank"] == 3
    assert metrics["latent/participation_ratio"] == pytest.approx(16 / 6)


def test_twonn_excludes_family():
    x = np.array([[0.0], [0.001], [1.0], [3.0]])
    groups = np.array([0, 0, 1, 1])
    ratios = np.array([3, 2.999 / 0.999, 1 / 0.999, 3 / 2.999])
    assert twonn_dimension(x, groups) == pytest.approx(1 / np.log(ratios).mean())
    assert twonn_dimension(x, np.zeros(4)) is None


def test_affine_probe_is_fit_only_on_train():
    x = np.arange(12.0).reshape(6, 2)
    y = x * [3, -2] + [1, 8]
    validation = y[3:].copy()
    validation[:, 1] += 10
    scores = linear_probe(x[:3], y[:3], x[3:], validation)
    assert scores["probe/prey_r2"] == pytest.approx(1)
    assert scores["probe/predator_r2"] == pytest.approx(1 - 300 / 32)
    assert scores["probe/mean_r2"] == pytest.approx(1 - 150 / 32)
