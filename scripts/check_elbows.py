"""Check context and width elbows on the saved validation sweep without rerunning selection."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import load_file
from sweep_reduction import CACHES

from pixels_to_equations.experiments import CONTEXTS, settings, sweep_folder


def elbow(errors):
    """Index of the largest drop below the chord in log error, or -1 if unresolved."""
    errors = np.asarray(errors, dtype=float)
    if errors.shape[-1] < 3 or not np.isfinite(errors).all() or np.any(errors <= 0):
        raise ValueError("An elbow needs at least three finite, positive errors")
    values = np.log(errors)
    x = np.linspace(0, 1, values.shape[-1])
    gap = (1 - x) * values[..., :1] + x * values[..., -1:] - values
    return np.where(gap.max(-1) > 1e-12, gap.argmax(-1), -1)


def null_errors(config, n_steps):
    """Training-mean forecast, with the same validation targets as the sweep."""
    cache = Path(config["cache"])
    train, val = [
        load_file(cache / f"{split}.safetensors")["latents"].double().numpy()
        for split in ("train", "val")
    ]
    skip = config["frame_skip"]
    first = (config["max_context_frames"] - 1) * skip
    starts = np.arange(first, val.shape[1] - n_steps * skip)
    times = starts[:, None] + skip * np.arange(1, n_steps + 1)
    residual = val[:, times] - train.mean(axis=(0, 1))
    return (residual**2).mean(axis=(1, 2, 3)) / train.var(axis=(0, 1)).mean()


def check(grid, null, draws=2000):
    """Include the original sample first, then paired resamples of seeds and videos."""
    _, _, seeds, videos = grid.shape
    rng = np.random.default_rng(42)
    sw = rng.multinomial(seeds, np.full(seeds, 1 / seeds), draws)
    vw = rng.multinomial(videos, np.full(videos, 1 / videos), draws)
    sw = np.vstack([np.ones(seeds), sw]) / seeds
    vw = np.vstack([np.ones(videos), vw]) / videos
    means = np.einsum("cwsv,ds,dv->dcw", grid, sw, vw, optimize=True)
    context_curve = np.column_stack([vw @ null, means.min(-1)])
    contexts = elbow(context_curve)
    if contexts[0] < 1:
        raise ValueError("No interior context elbow")
    width_curve = means[np.arange(draws + 1), np.maximum(contexts - 1, 0)]
    widths = elbow(width_curve) + 1
    if widths[0] < 1:
        raise ValueError("No interior width elbow")
    matched = (contexts == contexts[0]) & (widths == widths[0])
    return context_curve[0], width_curve[0], contexts[0], widths[0], matched[1:].mean()


def panel(ax, x, y, selected, title, xlabel):
    ax.semilogy(x, y, "o-", color="#087e83", lw=2.3)
    ax.plot(x[[0, -1]], y[[0, -1]], "--", color="#6e8695", lw=1.5)
    ax.scatter(selected, y[selected - x[0]], s=180, ec="#d55722", fc="none", lw=2.4, zorder=3)
    ax.set(title=title, xlabel=xlabel, xticks=x, ylabel="Validation NMSE")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.margins(0.1, 0.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", nargs="?", type=int, default=2192847)
    parser.add_argument(
        "--input", type=Path, help="Directory holding the re-scored validation errors"
    )
    args = parser.parse_args()
    base = args.input or sweep_folder("evaluation", "affine") / str(args.sweep)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for row, (system, cache) in enumerate(CACHES.items()):
        config, _ = settings("affine", system, 1, cache)
        errors = np.stack([np.load(base / f"{system}-ctx{k}.npy") for k in CONTEXTS])
        null = null_errors(config, errors.shape[-1])
        ctx, width, k, m, fraction = check(errors.mean(-1, dtype=float), null)
        print(f"{system}  context {k}  width {m}  paired bootstrap {fraction:.2%}")
        title = system.replace("_", " ").capitalize().replace("Lotka volterra", "Lotka–Volterra")
        panel(axes[row, 0], np.arange(len(ctx)), ctx, k, title, "Context frames")
        panel(
            axes[row, 1],
            np.arange(1, len(width) + 1),
            width,
            m,
            f"{title}  ·  {k}-frame context",
            "Reduced dimension",
        )
    fig.savefig(base / "elbows.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
