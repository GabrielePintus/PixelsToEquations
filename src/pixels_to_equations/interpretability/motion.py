"""Identify translation responses in paired images and change coordinates."""

import numpy as np


def shift(images, offsets):
    """Translate by at most one pixel on a uniform border. Positive y points up."""
    if np.abs(offsets).max() > 1:
        raise ValueError("Expected shifts within one pixel")
    if not (
        np.all(images[:, [0, -1]] == images[0, 0, 0])
        and np.all(images[:, :, [0, -1]] == images[0, 0, 0])
    ):
        raise ValueError("Cannot translate a nonuniform image border")
    return np.stack(
        [np.roll(im, (-dy, dx), axis=(0, 1)) for im, (dx, dy) in zip(images, offsets, strict=True)]
    )


def random_edits(n, width, seed):
    rng = np.random.default_rng(seed)
    possible = np.indices((3,) * width).reshape(width, -1).T - 1
    possible = possible[np.any(possible, axis=1)]
    return possible[rng.integers(len(possible), size=n)]


def fit_response(d, r):
    # Columns of J are mean changes per pixel. No intercept for this odd response.
    return np.linalg.lstsq(d, r, rcond=None)[0].T


def energy_score(actual, predicted):
    return 1 - np.sum((actual - predicted) ** 2) / np.sum(actual**2)


def centroid(images):
    border = images[:, :, 0, 0]
    weight = np.linalg.norm(images.astype(np.float32) - border[:, :, None, None], axis=-1)
    weight /= weight.sum(axis=(-2, -1), keepdims=True)
    y, x = np.indices(weight.shape[-2:])
    return np.stack([(weight * x).sum((-2, -1)), -(weight * y).sum((-2, -1))], axis=-1)


def position_basis(response):
    """Convert earlier/later shifts to position and four-frame displacement edits."""
    identity = np.eye(2)
    edits = np.block([[identity, -identity], [identity, np.zeros_like(identity)]])
    return edits, response @ edits
