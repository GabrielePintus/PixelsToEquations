"""Validation-based dimension selection with matched seeds and trajectories."""

import numpy as np


def predictive_dimension(errors, tolerance=0.01):
    """Select the smallest 1-based width within tolerance of the best mean NMSE."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not errors.size or not np.isfinite(errors).all() or tolerance < 0:
        raise ValueError(
            "Expected finite scores for consecutive widths and a nonnegative tolerance"
        )
    return int(np.flatnonzero(errors <= errors.min() + tolerance)[0] + 1)


def predictive_context_width(errors, tolerance=0.01):
    """Choose context first, then width, using one global NMSE cutoff for both.

    The grid is [context, width, seed, video], ordered from 1 on each search
    axis. Matched resampling keeps the same seeds and videos across the grid.
    """
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 4 or not errors.size or not np.isfinite(tolerance):
        raise ValueError(
            "Expected a nonempty [context, width, seed, video] grid and finite tolerance"
        )
    contexts, widths, seeds, videos = errors.shape
    ordered = errors.reshape(contexts * widths, seeds, videos)
    index = predictive_dimension(ordered.mean(axis=(1, 2)), tolerance) - 1
    frequencies = selection_stability(ordered, tolerance=tolerance)
    return index // widths + 1, index % widths + 1, frequencies.reshape(contexts, widths)


def selection_stability(errors, *, draws=2000, seed=0, tolerance=0.01):
    """Resample seeds and videos jointly across widths. Each video already averages starts."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 3 or not np.isfinite(errors).all():
        raise ValueError("Expected finite [width, seed, video] errors")
    widths, seeds, videos = errors.shape
    rng = np.random.default_rng(seed)
    # Bootstrap weights avoid materializing thousands of copies of the error cube.
    seed_counts = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=draws)
    video_counts = rng.multinomial(videos, np.full(videos, 1 / videos), size=draws)
    samples = np.einsum("wsv,dv->dws", errors, video_counts, optimize=True)
    scores = np.einsum("dws,ds->dw", samples, seed_counts) / (seeds * videos)
    selected = (scores <= scores.min(axis=1, keepdims=True) + tolerance).argmax(axis=1)
    return np.bincount(selected, minlength=widths) / draws
