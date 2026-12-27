"""Two-frame translation experiments and comparisons in visual coordinates."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from pixels_to_equations.interpretability.motion import energy_score, random_edits, shift

from .style import ink, orange, show_table, teal

labels = ["x", "y", "dx", "dy"]


def translation_response(encode, images, seed):
    d = random_edits(len(images), 2, seed)
    plus, minus = shift(images, d), shift(images, -d)
    return d, (encode(plus) - encode(minus)).double().numpy() / 2


def show_translations(val, d_val, r_val, Jz, axis_z, fraction):
    _fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    a, b, c = axes
    a.imshow(val[0, 1])
    a.set(title="One validation frame", xticks=[], yticks=[])
    a.spines[:].set_visible(True)
    proj = r_val @ axis_z[:, :2]
    angle = np.arctan2(d_val[:, 1], d_val[:, 0])
    b.scatter(*proj.T, c=angle, cmap="twilight", vmin=-np.pi, vmax=np.pi, s=12, alpha=0.65)
    for dx, dy, label in [(1, 0, "R"), (-1, 0, "L"), (0, 1, "U"), (0, -1, "D")]:
        vec = np.array([dx, dy]) @ Jz.T @ axis_z[:, :2]
        b.annotate("", xy=vec, xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": ink})
        b.text(*(1.14 * vec), label, ha="center", va="center", weight="bold")
    b.set(title="CNN responses by shift angle", xlabel="Mode 1", ylabel="Mode 2", aspect="equal")
    c.bar(np.arange(1, 17), 100 * fraction, color=[teal, teal] + ["#bacbd3"] * 14)
    c.set(
        title="Training response spectrum",
        xlabel="Mode",
        ylabel="Edit energy (%)",
        xticks=[1, 4, 8, 12, 16],
    )
    plt.show()


def history_encoder(encode, reducer):
    """Return the learned state and its central difference under a pair of shifts."""

    def q(history, edits=None):
        raw = history[:, :2].reshape(-1, *history.shape[2:])
        if edits is not None:
            raw = shift(raw, edits.reshape(-1, 2))
        features = encode(raw).reshape(len(history), -1)
        return reducer(features).double().numpy()

    def response(history, edits):
        return (q(history, edits) - q(history, -edits)) / 2

    return q, response


def joint_edits(train, encode, reducer, q, *, per_video, seed):
    # Encode the nine possible shifts of each frame once. Reuse them for random joint edits.
    offsets = np.indices((3, 3)).reshape(2, -1).T - 1
    raw = train[:, :2].reshape(-1, *train.shape[2:])
    bank = torch.stack([encode(shift(raw, np.tile(off, (len(raw), 1)))) for off in offsets])
    bank = bank.reshape(9, len(train), 2, -1)
    D = random_edits(len(train) * per_video, 4, seed)
    owner = np.repeat(np.arange(len(train)), per_video)

    def from_bank(edits):
        idx = (edits.reshape(-1, 2, 2) + 1) @ np.array([3, 1])
        codes = bank[idx, owner[:, None], np.arange(2)].flatten(1)
        return reducer(codes).double().numpy()

    plus, minus = from_bank(D), from_bank(-D)
    np.testing.assert_allclose(plus[:64], q(train[owner[:64]], D[:64]), atol=2e-4)
    return D, (plus - minus) / 2


def show_response(J, modes, gains, test_effects, test_edits):
    print(
        f"Global map explains {energy_score(test_effects, test_edits @ J.T):.1%} of validation edit energy."
    )
    print(f"Rank {np.linalg.matrix_rank(J)}   ·   Condition number {np.linalg.cond(J):.2f}")
    show_table(
        ["Temporal mode", "Earlier frame", "Later frame", "Gain"],
        [[i + 1, *modes[:, i], gains[i]] for i in range(2)],
        4,
    )


def matrix(ax, values, rows, cols, title):
    scale = abs(values).max()
    ax.imshow(values, cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set(
        title=title,
        xticks=range(len(cols)),
        xticklabels=cols,
        yticks=range(len(rows)),
        yticklabels=rows,
    )
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{v:.3f}",
            va="center",
            ha="center",
            fontsize=9,
            color="white" if abs(v) > 0.58 * scale else ink,
        )
    ax.spines[:].set_visible(False)


def show_modes(J, modes, gains):
    _fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    matrix(
        a, J, [f"Δq{i}" for i in range(4)], ["x₀", "y₀", "x₁", "y₁"], "Latent response per pixel"
    )
    for i in range(2):
        b.plot(
            [0, 1],
            modes[:, i],
            marker="o",
            lw=2,
            color=[teal, orange][i],
            label=f"Mode {i + 1}   ·   gain {gains[i]:.3f}",
        )
    b.set(
        xticks=[0, 1],
        xticklabels=["Earlier", "Later"],
        ylim=(-1.1, 1.1),
        ylabel="Shift weight",
        title="Learned temporal patterns",
    )
    b.axhline(0, color=ink, lw=0.7)
    b.legend(loc="lower center", ncols=2)
    plt.show()


def show_controls(recovered):
    _fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    matrix(a, recovered.mean(0), labels, labels, "Mean response to one-pixel edits")
    own = np.diagonal(recovered, axis1=1, axis2=2)
    b.boxplot(
        own,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#b9dfdc"},
        medianprops={"color": ink},
    )
    b.axhline(1, color=orange, ls="--", lw=1.2)
    b.set(title="Variation across validation videos", ylabel="Response on intended axis")
    plt.show()
    show_table(
        ["Edit", "Median own", "10th pct.", "90th pct.", "Median |other|"],
        [
            [
                name,
                np.median(own[:, i]),
                *np.quantile(own[:, i], [0.1, 0.9]),
                np.median(abs(np.delete(recovered[:, :, i], i, axis=1))),
            ]
            for i, name in enumerate(labels)
        ],
    )


def show_coordinates(obs, est):
    _fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
    for i, ax in enumerate(axes):
        x, y = obs[:, i], est[:, i]
        limits = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(limits, limits, ls="--", lw=1, color=ink)
        ax.scatter(x, y, color=teal, s=10, alpha=0.65)
        ax.set(
            title=f"{labels[i]}   ·   r = {np.corrcoef(x, y)[0, 1]:.2f}",
            xlabel="Image (px)",
            aspect="equal",
        )
    axes[0].set_ylabel("From the learned state (px)")
    plt.show()
    show_table(
        ["Variable", "Correlation", "Centered R²", "RMSE (px)"],
        [
            [name, np.corrcoef(x, y)[0, 1], energy_score(x, y), np.mean((x - y) ** 2) ** 0.5]
            for name, x, y in zip(labels, obs.T, est.T)
        ],
    )


def show_increments(C, c):
    show_table(
        ["Increment", *labels, "Constant"],
        [[f"Δ {name}", *row, off] for name, row, off in zip(labels, C, c)],
        5,
    )


def show_acceleration(obs, accel, pred):
    _fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), layout="constrained")
    for i, ax in enumerate(axes):
        ax.scatter(obs[:, i + 2], pred[:, i], color=teal, s=14, alpha=0.55, label="Symbolic update")
        ax.axhline(accel[:, i].mean(), color=orange, lw=2, ls="--", label="Mean from images")
        ax.axhline(0, color=ink, lw=0.65)
        ax.set(title=["Horizontal", "Vertical"][i], xlabel="Centered displacement (px per step)")
    axes[0].set_ylabel("Change in displacement (px per step²)")
    axes[1].legend()
    plt.show()
    show_table(
        ["Axis", "Video mean", "Equation mean", "Equation SD", "Paired RMSE"],
        [
            [label, u.mean(), v.mean(), v.std(), np.mean((u - v) ** 2) ** 0.5]
            for label, u, v in zip(["Right", "Up"], accel.T, pred.T)
        ],
        4,
    )
