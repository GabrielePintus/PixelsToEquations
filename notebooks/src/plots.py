"""Video and coordinate views. Simulator labels are used only for these figures."""

import lance
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .reference import ROOT, open_video, read_images
from .style import ink, orange


def show_video(system, trajectory):
    """Show five observations and, for the projectile, the complete flight."""
    frames, meta = open_video(system)
    cfg = meta["config"]
    steps, fps = cfg["steps"], cfg["fps"]
    videos = cfg["families"] * cfg["replicas"]
    if not 0 <= trajectory < videos:
        raise ValueError(f"Choose a trajectory from 0 to {videos - 1}.")
    family = trajectory // cfg["replicas"]
    ids = np.linspace(0, steps - 1, 5).round().astype(int)
    images = read_images(frames, trajectory * steps + ids)
    states = lance.dataset(str(ROOT / "data" / system / "states.lance"))
    particles = system == "lotka_volterra"
    if particles:
        counts = states.take((family * steps + ids).tolist()).to_pylist()

    _fig, axes = plt.subplots(
        1, len(ids), figsize=(10.6, 2.55 if particles else 2.45), layout="constrained"
    )
    for j, (ax, t, image) in enumerate(zip(axes, ids, images)):
        ax.imshow(image)
        ax.set_title(f"Frame {t}  ·  {t / fps:.2f} s", fontsize=10)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(True)
        if particles:
            pop = counts[j]
            ax.text(0.01, -0.13, f"Prey {pop['prey']:.0f}", transform=ax.transAxes, color="#2563eb")
            ax.text(
                0.99,
                -0.13,
                f"Pred. {pop['predator']:.0f}",
                transform=ax.transAxes,
                color=orange,
                ha="right",
            )
    plt.show()
    if not particles:
        path = states.take((family * steps + np.arange(steps)).tolist(), columns=["x", "y"])
        x, y = (column.to_numpy() for column in path.columns)
        _flight(x, y, ids, fps, trajectory, meta["splits"][family])
    return cfg


def _flight(x, y, ids, fps, trajectory, split):
    steps = len(x)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot(x, y, color=ink, lw=1, zorder=1)
    dots = ax.scatter(x, y, c=np.arange(steps) / fps, cmap="viridis", s=18, linewidths=0)
    ax.scatter(x[ids], y[ids], s=68, edgecolors=ink, facecolors="white", zorder=3)
    for t in ids:
        ax.annotate(
            str(t),
            (x[t], y[t]),
            xytext=(0, -17 if t in (0, steps - 1) and y[t] > 0.1 else 9),
            textcoords="offset points",
            ha="center",
            color=ink,
            weight="bold",
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Horizontal position", ylabel="Height")
    ax.set_title(
        f"Trajectory {trajectory}  ·  {split}  ·  {steps} frames",
        color=ink,
        weight="bold",
        pad=12,
    )
    ax.set_axisbelow(True)
    ax.grid(color="#e6eef1")
    ax.spines[:].set_color("#becbd2")
    fig.colorbar(dots, ax=ax, shrink=0.85, label="Time (s)")
    plt.show()


def _sample_points(states, labels, count, seed):
    idx = np.random.default_rng(seed).choice(len(labels), count, replace=False)
    return states.reshape(-1, states.shape[-1])[idx], labels[idx]


def populations(states, labels, *, count=20_000, seed=42):
    points, colors = _sample_points(states, labels, count, seed)
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.3), layout="constrained", sharex=True, sharey=True
    )
    for j, (ax, label, cmap) in enumerate(zip(axes, ["Prey", "Predator"], ["Blues", "Oranges"])):
        values = colors[:, j]
        dots = ax.scatter(*points.T, c=values, s=4, cmap=cmap, linewidths=0, vmin=values.min() - 10)
        ax.set(xlabel="$q_0$", ylabel="$q_1$", aspect="equal", title=label)
        fig.colorbar(dots, ax=ax, shrink=0.82, label="Population")
    plt.show()


def flight_coordinates(states, labels, planes, *, count=20_000, seed=42):
    points, colors = _sample_points(states, labels, count, seed)
    titles = ["Horizontal position", "Height", "Horizontal velocity", "Vertical velocity"]

    fig, axes = plt.subplots(
        len(planes),
        4,
        figsize=(12, 2.8 * len(planes) + 0.5),
        layout="constrained",
        squeeze=False,
        sharex="row",
        sharey="row",
    )
    for j, title in enumerate(titles):
        for row, (a, b) in enumerate(planes):
            ax = axes[row, j]
            dots = ax.scatter(
                points[:, a],
                points[:, b],
                c=colors[:, j],
                s=1.5,
                linewidths=0,
                cmap="viridis" if j < 2 else "coolwarm",
                rasterized=True,
            )
            ax.set(xlabel=rf"$q_{a}$", ylabel=rf"$q_{b}$")
        axes[0, j].set_title(title)
        fig.colorbar(dots, ax=axes[:, j], location="bottom", shrink=0.8, pad=0.04)
    plt.show()


def orbits(states, families, cfg, percentiles=(10, 50, 90)):
    spread = np.linalg.norm(states.std(axis=1), axis=1)
    examples = spread.argsort()[(np.array(percentiles) / 100 * len(spread)).astype(int)]
    steps = cfg["steps"]
    time = np.arange(steps - states.shape[1], steps) / cfg["fps"]
    families = families.reshape(states.shape[:2])[:, 0]
    fig, axes = plt.subplots(
        1,
        len(percentiles),
        figsize=(11, 3.9),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    axes = axes[0]
    for ax, i, pct in zip(axes, examples, percentiles):
        path = states[i]
        segments = np.stack([path[:-1], path[1:]], axis=1)
        line = LineCollection(segments, cmap="viridis", linewidth=1.6)
        line.set_array((time[:-1] + time[1:]) / 2)
        line.set_clim(time[0], time[-1])
        ax.add_collection(line)
        ax.scatter(*path.T, c=time, cmap="viridis", s=9, linewidths=0)
        for j, marker, label in [(0, "o", "Start"), (-1, "X", "End")]:
            ax.scatter(
                *path[j], s=60, marker=marker, c="white", edgecolors=ink, zorder=3, label=label
            )
        ax.set_title(f"{pct}th percentile · Family {families[i]}")
        ax.set(xlabel="$q_0$", aspect="equal")
        ax.grid()
        ax.margins(0.12)
    axes[0].set_ylabel("$q_1$")
    axes[0].legend(loc="upper left", handletextpad=0.1)
    fig.colorbar(line, ax=axes, label="Time (s)", shrink=0.8)
    plt.show()
