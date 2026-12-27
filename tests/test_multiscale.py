import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import chi2

from pixels_to_equations.evaluation.diagnostics import twonn_dimension
from pixels_to_equations.evaluation.multiscale import abide, gride, neighbor_table


@pytest.mark.parametrize("distinct", [False, True])
def test_multiscale_neighbors_and_gride(distinct):
    rng = np.random.default_rng(42)
    family = np.repeat(np.arange(12), 21)
    # Force repeated expansions of the neighborhood for individual families.
    x = family[:, None] + rng.normal(0, 0.02, (len(family), 2))
    distances, neighbors = neighbor_table(x, 8, families=family if distinct else None)
    for i, row in enumerate(cdist(x, x)):
        eligible = np.arange(len(x)) != i
        if distinct:
            eligible = family != family[i]
            expected = [np.min(row[family == f]) for f in np.unique(family[eligible])]
        else:
            expected = row[eligible]
        np.testing.assert_allclose(distances[i], sorted(expected)[:8])
        np.testing.assert_allclose(distances[i], row[neighbors[i]])
    groups = family if distinct else np.arange(len(x))
    assert gride(distances, 1) == pytest.approx(twonn_dimension(x, groups, distinct_families=True))


def test_gride_recovers_known_beta_ratio_and_is_scale_invariant():
    rng = np.random.default_rng(0)
    k = 8
    ratio = rng.beta(k, k, size=20_000) ** (1 / 4)
    distances = np.ones((len(ratio), 2 * k))
    distances[:, :k] = ratio[:, None]
    assert gride(distances, k) == pytest.approx(4, abs=0.04)
    assert gride(distances * 100, k) == pytest.approx(gride(distances, k))


def test_abide_matches_volume_test_and_binomial_update():
    x = np.random.default_rng(37).normal(size=(600, 3))
    r, ids = neighbor_table(x, 72)
    result = abide(r, ids, max_iter=1)
    d = gride(r, 1)
    threshold = chi2.isf(0.01, 1)
    ratio = 0.2032 ** (1 / d)
    counts, trials = 0, 0
    for i, row in enumerate(r):
        for k in range(3, 71):
            j = ids[i, k]
            vi, vj = row[k - 1] ** d, r[j, k - 1] ** d
            statistic = 2 * k * np.log((vi + vj) ** 2 / (4 * vi * vj))
            if statistic > threshold:
                break
        else:
            k = 71
        assert result.ranks[i] == k
        counts += np.sum(row < row[k - 1] * ratio)
        trials += k - 1
    assert result.dimensions[1] == pytest.approx(np.log(counts / trials) / np.log(ratio))
    np.testing.assert_allclose(abide(10 * r, ids).dimensions, abide(r, ids).dimensions)


def test_invalid_neighbors_and_ties():
    x = np.arange(10.0)[:, None]
    with pytest.raises(ValueError, match="families"):
        neighbor_table(x, 5, families=np.arange(10) % 5)
    with pytest.raises(ValueError, match="ratios"):
        gride(np.ones((6, 4)), 2)
    with pytest.raises(ValueError, match="ranks"):
        gride(np.ones((6, 4)), 3)


def test_scale_estimates_keep_first_duplicate_and_cache(tmp_path):
    from pixels_to_equations.evaluation.multiscale import scale_estimates

    x = np.random.default_rng(42).normal(size=(800, 2))
    x[-1] = x[0]
    groups = np.arange(len(x)) // 2
    params = {"max_rank": 32, "cache_dir": tmp_path}
    result = scale_estimates(x, families=groups, **params)
    assert result["samples"] == 800
    assert result["unique"] == 799
    assert result["orders"] == [2, 4, 8, 16, 32]
    assert result["gride"][0] == pytest.approx(
        twonn_dimension(x[:-1], groups[:-1], distinct_families=True)
    )
    assert result == scale_estimates(x, families=groups, **params)
    assert scale_estimates(x, **params)["neighbors"] == "standard"
    assert len(list(tmp_path.glob("*.json"))) == 2
