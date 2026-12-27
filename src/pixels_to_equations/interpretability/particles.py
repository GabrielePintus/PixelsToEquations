"""Occlude and relocate isolated foreground objects without simulator labels."""

import numpy as np
from scipy import ndimage


def patch(y, x):
    return np.s_[y - 2 : y + 3, x - 2 : x + 3]


def edits(images, seed, limit=20):
    """Return image indices, positions, crops and paired occlusion/relocation edits."""
    rng = np.random.default_rng(seed)
    owners, positions, patches, erased, moved = [], [], [], [], []
    for i, image in enumerate(images):
        bg = np.median(image[[0, -1]], axis=(0, 1)).astype(np.uint8)
        d = np.linalg.norm(image.astype(float) - bg, axis=-1) / 255
        peaks = (d > 0.4) & (d == ndimage.maximum_filter(d, 5))
        ring = np.ones((7, 7), bool)
        ring[2:-2, 2:-2] = False
        isolated = ndimage.maximum_filter(d, footprint=ring) < 0.12
        valid = np.zeros_like(peaks)
        valid[4:-4, 4:-4] = True
        candidates = rng.permutation(np.argwhere(peaks & isolated & valid))
        empty = np.argwhere(valid & (ndimage.maximum_filter(d, 7) < 0.04))
        if not len(empty):
            continue
        selected = []
        for y, x in candidates:
            if any(max(abs(y - a), abs(x - b)) < 5 for a, b in selected):
                continue
            selected.append((y, x))
            p = patch(y, x)
            a = image.copy()
            a[p] = bg
            b = a.copy()
            b[patch(*empty[rng.integers(len(empty))])] = image[p]
            owners.append(i)
            positions.append((y, x))
            patches.append(image[p])
            erased.append(a)
            moved.append(b)
            if len(selected) == limit:
                break
    if not owners:
        raise ValueError("No isolated foreground objects with empty relocation sites")
    return np.array(owners), np.array(positions), np.stack(patches), erased, moved


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def appearance(patches):
    background = np.median(patches[:, [0, -1]], axis=(1, 2))
    return unit(background - patches.mean(axis=(1, 2)))


def averages(values, labels):
    return np.stack([values[labels == i].mean(axis=0) for i in np.unique(labels)])
