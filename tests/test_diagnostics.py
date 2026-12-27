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
    assert twonn_dimension(x, groups, distinct_families=True) is None


@pytest.mark.parametrize("distinct", [False, True])
def test_twonn_matches_exhaustive_search_with_dense_families(distinct):
    # The nearest two other families can lie well beyond the first eight points.
    groups = np.repeat([3, 10, 42, 99], [19, 16, 11, 3])
    x = groups[:, None] + np.random.default_rng(42).normal(size=(len(groups), 2)) * 0.1
    ratios = []
    for point, family in zip(x, groups):
        distances = np.linalg.norm(x - point, axis=1)
        if distinct:
            eligible = [distances[groups == g].min() for g in np.unique(groups) if g != family]
        else:
            eligible = distances[groups != family]
        first, second = sorted(eligible)[:2]
        ratios.append(second / first)
    assert twonn_dimension(x, groups, distinct_families=distinct) == pytest.approx(
        1 / np.log(ratios).mean()
    )


def test_twonn_skips_zero_distances_and_ties_after_family_exclusion():
    x = np.array([[0.0], [0.0], [1.0], [2.0]])
    assert twonn_dimension(x[:3], np.arange(3), distinct_families=True) is None
    # Tied distances to two frames of one family are a single candidate.
    assert twonn_dimension(x, [0, 0, 1, 2], distinct_families=True) == pytest.approx(1 / np.log(2))


def test_affine_probe_is_fit_only_on_train():
    x = np.arange(12.0).reshape(6, 2)
    y = x * [3, -2] + [1, 8]
    validation = y[3:].copy()
    validation[:, 1] += 10
    scores = linear_probe(x[:3], y[:3], x[3:], validation)
    assert scores["probe/prey_r2"] == pytest.approx(1)
    assert scores["probe/predator_r2"] == pytest.approx(1 - 300 / 32)
    assert scores["probe/mean_r2"] == pytest.approx(1 - 150 / 32)
