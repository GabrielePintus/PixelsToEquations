"""Multiscale dimension diagnostics on frozen embeddings.

GRIDE: Denti et al. (2022), doi:10.1038/s41598-022-20991-1.
ABIDE: Di Noia et al. (2026), doi:10.1038/s41598-026-48005-4.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import chi2


def neighbor_table(points, max_rank=350, *, families=None, workers=1):
    """Return sorted Euclidean distances and indices, excluding the query.

    Supplying family IDs also excludes the entire query family and keeps
    only the closest representative of each other family. This is a
    trajectory-based modification of the published sampling scheme.
    """
    tree = cKDTree(points)
    n = tree.n
    if not 1 <= max_rank < n:
        raise ValueError("Need more points than the largest neighbor rank")
    if families is not None:
        families = np.asarray(families)
        if families.shape != (n,) or len(np.unique(families)) <= max_rank:
            raise ValueError("Need one ID per point and more families than the largest rank")

    distances = np.empty((n, max_rank))
    indices = np.empty((n, max_rank), dtype=np.int32)
    pending = np.arange(n)
    # Start with a modest surplus for repeated families. Expand only rows
    # without enough distinct neighbors, bounding the temporary array size.
    k = min(n, 2 * max_rank if families is not None else max_rank + 1)
    while len(pending):
        remaining = []
        block_size = max(1, 1_000_000 // k)
        for start in range(0, len(pending), block_size):
            ids = pending[start : start + block_size]
            d, j = tree.query(tree.data[ids], k=k, workers=workers)
            if families is None:
                keep = j != ids[:, None]
            else:
                groups = families[j]
                order = np.argsort(groups, axis=1, kind="stable")
                sorted_groups = np.take_along_axis(groups, order, axis=1)
                unique = np.ones_like(groups, dtype=bool)
                unique[:, 1:] = sorted_groups[:, 1:] != sorted_groups[:, :-1]
                keep = np.empty_like(unique)
                np.put_along_axis(keep, order, unique, axis=1)
                keep &= groups != families[ids, None]
            ready = keep.sum(axis=1) >= max_rank
            remaining.append(ids[~ready])
            # Extract the first max_rank eligible candidates in distance order.
            row, col = np.nonzero(keep)
            offsets = np.searchsorted(row, np.flatnonzero(ready))
            chosen = col[offsets[:, None] + np.arange(max_rank)]
            rows = np.flatnonzero(ready)[:, None]
            distances[ids[ready]] = d[rows, chosen]
            indices[ids[ready]] = j[rows, chosen]
        pending = np.concatenate(remaining)
        k = min(2 * k, n)
    return distances, indices


def gride(distances, k):
    """Fit the GRIDE likelihood for ranks k and 2k, skipping zeros and ties.

    Under local homogeneity (r_k/r_2k)**d follows Beta(k, k). At k=1
    the maximum likelihood estimate is the repository's TwoNN statistic.
    """
    if k < 1 or 2 * k > distances.shape[1]:
        raise ValueError("Need neighbor ranks k and 2k")
    near, far = distances[:, k - 1], distances[:, 2 * k - 1]
    valid = (near > 0) & (far > near) & np.isfinite(far)
    if not valid.any():
        raise ValueError("No valid distance ratios")
    log_ratio = np.log(far[valid] / near[valid])
    if k == 1:
        return float(1 / log_ratio.mean())

    def score(d):
        with np.errstate(over="ignore"):
            return (
                1 / d
                - k * log_ratio.mean()
                + (k - 1) * np.mean(log_ratio / np.expm1(d * log_ratio))
            )

    # expm1(x) >= x gives an upper bound on the positive root.
    return float(brentq(score, 1e-10, 1 / log_ratio.mean()))


@dataclass
class AdaptiveEstimate:
    dimensions: np.ndarray
    ranks: np.ndarray
    converged: bool


def abide(distances, indices, *, alpha=0.01, tolerance=1e-3, max_iter=30):
    """Iterate the adaptive binomial estimator from a TwoNN initial value.

    Tables omit the query, so column k-1 contains the k-th neighbor.
    Follow the DADApy k-star convention, starting at rank 3 and stopping
    at the first rejection or one below the table width.
    """
    n, width = distances.shape
    if indices.shape != distances.shape or width < 4:
        raise ValueError("Need matching distance and index tables with at least four neighbors")
    if not 0 < alpha < 1 or tolerance <= 0 or max_iter < 1:
        raise ValueError("Invalid ABIDE parameters")
    if np.any(distances[:, 2] <= 0) or not np.isfinite(distances).all():
        raise ValueError("ABIDE requires finite distances and positive third-neighbor radii")

    history = [gride(distances, 1)]
    # For rank k compare volumes at i and its (k+1)-th neighbor j.
    # The likelihood ratio is 4k log cosh(d log(r_ik/r_jk)/2).
    # Invert the threshold once, avoiding powers of tiny radii.
    ranks = np.arange(3, width - 1)
    cutoff = 2 * np.arccosh(np.exp(chi2.isf(alpha, 1) / (4 * ranks)))
    rows = np.arange(n)
    converged = False
    for _ in range(max_iter):
        d = history[-1]
        chosen = np.full(n, width - 1)
        active = rows
        for k, limit in zip(ranks, cutoff / d):
            j = indices[active, k]
            reject = np.abs(np.log(distances[active, k - 1] / distances[j, k - 1])) > limit
            chosen[active[reject]] = k
            active = active[~reject]
            if not len(active):
                break

        ratio = min(0.975, 0.2032 ** (1 / d))
        inner = ratio * distances[rows, chosen - 1]
        count = np.count_nonzero(distances[:, : chosen.max()] < inner[:, None])
        # The outer boundary point is excluded from the binomial trials.
        if not 0 < count < (chosen - 1).sum():
            raise ValueError("Degenerate binomial counts")
        updated = np.log(count / (chosen - 1).sum()) / np.log(ratio)
        history.append(updated)
        if abs(updated - d) <= tolerance:
            converged = True
            break
    return AdaptiveEstimate(np.array(history), chosen, converged)


def scale_estimates(points, *, families=None, max_rank=350, workers=1, cache_dir=None):
    """Run GRIDE and ABIDE on the same unique points and neighbor table.

    Exact repeats can make the local volume vanish. Retain the first copy
    and its family in sample order. Only the small summaries are cached.
    """
    points = np.asarray(points)
    if families is not None:
        families = np.asarray(families)
        if families.shape != (len(points),):
            raise ValueError("Expected one family ID per point")
    if cache_dir is not None:
        key = hashlib.sha256(f"multiscale-v1:{max_rank}:{points.shape}:{points.dtype}".encode())
        key.update(points.tobytes())
        if families is not None:
            key.update(families.tobytes())
        path = Path(cache_dir) / f"{key.hexdigest()[:20]}.json"
        if path.is_file():
            return json.loads(path.read_text())

    _, first = np.unique(points, axis=0, return_index=True)
    first.sort()
    groups = None if families is None else families[first]
    distances, indices = neighbor_table(points[first], max_rank, families=groups, workers=workers)
    estimate = abide(distances, indices)
    orders = [2**i for i in range(1, max_rank.bit_length())]
    result = {
        "samples": len(points),
        "unique": len(first),
        "neighbors": "standard" if groups is None else "distinct",
        "max_rank": max_rank,
        "orders": orders,
        "gride": [gride(distances, order // 2) for order in orders],
        "radii": [float(distances[:, order - 1].mean()) for order in orders],
        "abide": estimate.dimensions.tolist(),
        "converged": estimate.converged,
        "mean_k": float(estimate.ranks.mean()),
        "median_k": float(np.median(estimate.ranks)),
        "cap": int(np.sum(estimate.ranks == max_rank - 1)),
    }
    if cache_dir is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
    return result
