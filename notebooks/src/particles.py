"""Visualize particle interventions and check the change of coordinates."""

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Math, display
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA

from pixels_to_equations.interpretability.particles import patch

from .style import ink, orange, show_table, teal

names = list("ABCDEF")
colors = [teal, "#9854a3", "#ba7b18", "#3777ac", "#644439", "#647382"]


def show_edit(train, owner, pos, crops, erased, dz):
    _fig, axes = plt.subplots(
        1,
        4,
        figsize=(10.6, 2.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.4, 1, 1, 2]},
    )
    y, x = pos[0]
    axes[0].imshow(train[owner[0]])
    axes[0].add_patch(Rectangle((x - 3.5, y - 3.5), 7, 7, fill=False, lw=1.5, ec=ink))
    for ax, a, title in zip(
        axes[:3], [None, crops[0], erased[0][patch(y, x)]], ["Input", "Patch", "Erased"]
    ):
        if a is not None:
            ax.imshow(a, interpolation="nearest")
        ax.set(title=title, xticks=[], yticks=[])
        ax.spines[:].set_visible(True)
    axes[3].bar(np.arange(16), dz[0], color=teal)
    axes[3].axhline(0, lw=0.8, color=ink)
    axes[3].set(
        title="One edit in 16D", xlabel="Encoder channel", ylabel="Δz", xticks=[0, 5, 10, 15]
    )
    plt.show()


def show_groups(directions, groups, sil, crops, seed=42):
    K = len(np.unique(groups))
    pca = PCA(2).fit(directions)
    xy = pca.transform(directions)
    _fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.1), layout="constrained")
    a.plot(list(sil), list(sil.values()), color=ink, marker="o")
    a.scatter(K, sil[K], color=teal, s=90, zorder=3)
    a.set(
        title="Partition quality",
        xlabel="Number of groups",
        ylabel="Cosine silhouette",
        xticks=list(sil),
        ylim=(min(0, min(sil.values())), 1.05),
    )
    a.grid(axis="y")
    for i in range(K):
        b.scatter(*xy[groups == i].T, color=colors[i], s=9, alpha=0.55, label=names[i])
    b.set(title="Directions of local effects", xlabel="PC 1", ylabel="PC 2")
    b.legend()
    plt.show()

    rng = np.random.default_rng(seed)
    _fig, axes = plt.subplots(K, 1, figsize=(9.6, 0.75 * K + 0.4), layout="constrained")
    for i, ax in enumerate(axes):
        ids = np.flatnonzero(groups == i)
        picked = rng.choice(ids, 16, replace=len(ids) < 16)
        strip = np.concatenate(
            [np.pad(crops[j], ((1, 1), (1, 1), (0, 0)), constant_values=255) for j in picked],
            axis=1,
        )
        ax.imshow(strip, interpolation="nearest")
        ax.set(xticks=[], yticks=[], ylabel=f"{names[i]}   ·   {len(ids)}", frame_on=False)
        ax.yaxis.label.set(rotation=0, ha="right", va="center", color=colors[i], weight="bold")
    plt.show()
    print(f"Best silhouette {sil[K]:.3f} at K = {K}")


def norm(values):
    return np.linalg.norm(values, axis=-1)


def show_agreement(visual, response, alignment, ratio, videos):
    rows = []
    for i in np.unique(visual):
        mask = visual == i
        rows.append(
            [
                names[i],
                int(mask.sum()),
                np.mean(response[mask] == i),
                np.median(alignment[mask]),
                np.median(ratio[mask]),
            ]
        )
    show_table(
        ["Appearance", "Edits", "Agreement", "Median cosine", "Median move / erase"], rows, 4
    )
    print(
        f"{(visual == response).sum()} of {len(visual)} assignments agree across {videos} new videos."
    )


def pair_error(encode, vid, loc, removed, zv, effects):
    """Erase two disjoint patches in the same frame and test additivity."""
    pairs = []
    for i in np.unique(vid):
        ids = np.flatnonzero(vid == i)
        pairs.extend(ids[: 2 * (len(ids) // 2)].reshape(-1, 2))
    a, b = np.array(pairs).T
    both = []
    for j, k in pairs:
        image = removed[j].copy()
        p = patch(*loc[k])
        image[p] = removed[k][p]
        both.append(image)
    joint = (zv[vid[a]] - encode(both)).numpy()
    return norm(joint - effects[a] - effects[b]) / (norm(effects[a]) + norm(effects[b]))


def show_controls(val, vid, loc, response, ratio, error, K):
    _fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
    for ax, image, title in zip(
        axes[:2],
        [val[0], np.full_like(val[0], 255)],
        ["Validation frame", "Group from the CNN response"],
    ):
        ax.imshow(image)
        ax.set(title=title, xticks=[], yticks=[])
        ax.spines[:].set_visible(True)
    for i in range(K):
        y, x = loc[(vid == 0) & (response == i)].T
        axes[1].scatter(x, y, color=colors[i], label=names[i], s=30)
        axes[0].scatter(x, y, edgecolor=colors[i], facecolor="none", s=95, lw=0.9)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=K)
    for values, label, color in [(ratio, "Move / erase", teal), (error, "Pair error", orange)]:
        axes[2].plot(
            np.sort(values), np.arange(1, len(values) + 1) / len(values), label=label, color=color
        )
    axes[2].set(
        xscale="log",
        xlabel="Relative effect",
        ylabel="Fraction at or below",
        title="Position and additivity",
    )
    axes[2].grid(axis="y")
    axes[2].legend()
    plt.show()
    show_table(
        ["Control", "Trials", "Median", "90th percentile"],
        [
            [label, len(v), np.median(v), np.quantile(v, 0.9)]
            for label, v in [("Move / erase", ratio), ("Pair error", error)]
        ],
        4,
    )


def show_basis(B, ds, visual):
    K = len(B)
    show_table(
        ["Group", "Mean Δq₀", "Mean Δq₁", "Median own Δs", "Median |other Δs|"],
        [
            [
                names[i],
                *B[:, i],
                np.median(ds[visual == i, i]),
                np.median(abs(ds[visual == i, 1 - i])),
            ]
            for i in range(K)
        ],
        4,
    )
    print(f"Condition number of B  ·  {np.linalg.cond(B):.2f}")


def show_alignment(dv, B, ds, visual):
    K = len(B)
    _fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for ax, points, basis, title, labels in [
        (axes[0], dv, B, "Learned coordinates", ("Δq₀", "Δq₁")),
        (axes[1], ds, np.eye(K), "Coordinates aligned with edits", ("Δs A", "Δs B")),
    ]:
        ax.axhline(0, color="#ccd7df", lw=1)
        ax.axvline(0, color="#ccd7df", lw=1)
        for i in range(K):
            ax.scatter(*points[visual == i].T, s=12, color=colors[i], alpha=0.38, label=names[i])
            ax.annotate(
                "",
                xy=basis[:, i],
                xytext=(0, 0),
                arrowprops={"arrowstyle": "-|>", "lw": 2, "color": colors[i], "mutation_scale": 14},
            )
        ax.set(xlabel=labels[0], ylabel=labels[1], title=title, aspect="equal")
        ax.legend()
    plt.show()


def rounded(expr):
    return expr.xreplace({v: v.evalf(4) for v in expr.atoms(sp.Float)})


def show_increments(s, delta):
    for variable, increment in zip(s, delta):
        display(Math(r"\Delta " + sp.latex(variable) + "=" + sp.latex(rounded(increment))))


def verify_coordinates(u, G, s, delta, B, states, info):
    g = sp.lambdify(u, list(G), "numpy")
    step_s = sp.lambdify(s, list(sp.Matrix(s) + delta), "numpy")
    U = (states - info["centered"]["center"]).T
    S = np.linalg.solve(B, U)
    errors = []
    for _ in range(info["horizon"]):
        U = np.array(g(*U))
        S = np.array(step_s(*S))
        errors.append(np.max(np.abs(U - B @ S)))
    assert max(errors) < 1e-9
    print(f"Maximum coordinate round-trip error over {len(errors)} updates  ·  {max(errors):.2e}")
