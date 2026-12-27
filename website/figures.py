"""Render static paper figures from the selected run. Run from the repository root."""

import csv
import json
from io import BytesIO
from pathlib import Path

import lance
import matplotlib as mpl
import numpy as np
import torch
import yaml
from matplotlib import font_manager
from matplotlib.path import Path as VectorPath
from matplotlib.textpath import TextPath
from PIL import Image
from safetensors.torch import load_file
from scipy.ndimage import maximum_filter

from pixels_to_equations.models.reduction import PredictiveAutoencoder

OUT = Path(__file__).parent / "public/figures"
DATA = Path("outputs/evaluation/unified/affine/2192847/symbolic/test")
BLUE, ORANGE = "#235bb6", "#e07536"
INK = "#263549"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" font-family="Georgia,serif" fill="{}">'


def save(name, parts, width=220, height=170):
    svg = SVG.format(width, height, INK) + "\n".join(parts) + "</svg>\n"
    (OUT / f"{name}.svg").write_text(svg)


def line(points, color, width=1, extra=""):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {extra}/>'


def circle(x, y, r, color, extra=""):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" {extra}/>'.replace(
        " />", "/>"
    )


def use_katex_fonts():
    """Typeset math with the site's KaTeX fonts, as in the architecture diagrams."""
    for font in ["KaTeX_Main-Regular.ttf", "KaTeX_Math-Italic.ttf"]:
        font_manager.fontManager.addfont(OUT.parent / "vendor/fonts" / font)
    mpl.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": "KaTeX_Main",
            "mathtext.it": "KaTeX_Math:italic",
            "mathtext.fallback": "cm",
        }
    )


def math(x, baseline, tex, size=16, anchor="start"):
    """Math label as outlines in the KaTeX fonts, so the SVG needs no web fonts."""
    glyphs = TextPath((0, 0), f"${tex}$", size=size)
    bounds = glyphs.get_extents()
    shift = {"start": bounds.x0, "middle": (bounds.x0 + bounds.x1) / 2, "end": bounds.x1}[anchor]
    commands = {
        VectorPath.MOVETO: "M",
        VectorPath.LINETO: "L",
        VectorPath.CURVE3: "Q",
        VectorPath.CURVE4: "C",
        VectorPath.CLOSEPOLY: "Z",
    }
    d = "".join(
        commands[c] + ("" if c == VectorPath.CLOSEPOLY else " ".join(f"{n:.2f}" for n in p))
        for p, c in glyphs.iter_segments(simplify=False)
    )
    return f'<path transform="translate({x - shift:.2f} {baseline}) scale(1 -1)" aria-label="{tex}" d="{d}"/>'


def text(x, y, label, extra=""):
    return f'<text x="{x}" y="{y}" {extra}>{label}</text>'


def video(images):
    parts = []
    for i, img in enumerate(images):
        x, y = 77 - 29 * i, 7 + 15 * i
        parts.append(f'<g transform="translate({x},{y}) scale(1.10)">')
        parts.append('<rect width="112" height="112" rx="3" stroke="#90a5bc" fill="white"/>')
        intensity = np.linalg.norm(255.0 - img, axis=-1)
        for row, col in np.argwhere(
            (intensity > 100) & (intensity == maximum_filter(intensity, 3))
        ):
            color = BLUE if img[row, col, 2] > img[row, col, 0] else ORANGE
            parts.append(circle(col, row, 1.3, color))
        parts.append("</g>")
    save("video", parts)


def features(z):
    """Schematic CNN stages followed by the actual frame embedding."""
    parts, links = [], []
    # Spatial resolution shrinks and the number of channels grows left to right.
    # The grids illustrate scale, not pixel counts. Channels stack to the left.
    stages = [
        (9, 52, 126, 10, "#e5f0ff", 2),
        (78, 36, 90, 7, "#bfd8fa", 3),
        (131, 23, 60, 5, "#88b4ee", 4),
        (171, 13, 36, 3, "#538cdb", 5),
    ]
    # Grid cell (column, row) of the top-left corner of each 2 x 2 receptive patch.
    cells = [(4, 3), (3, 2), (2, 2), (1, 1)]

    def origin(i):
        x, width, height = stages[i][:3]
        return x, 85 - height / 2 + width * 0.23

    def page(i, u, v):
        """Page coordinates of the point (u, v) on the front face of stage i."""
        x, y = origin(i)
        return x + u, y - 0.46 * u + v

    def patch_of(i):
        """Corners of the receptive patch of stage i, in face coordinates."""
        _, width, height, n = stages[i][:4]
        c, r = cells[i]
        du, dv = width / n, height / n
        return [
            (c * du, r * dv),
            ((c + 2) * du, r * dv),
            ((c + 2) * du, (r + 2) * dv),
            (c * du, (r + 2) * dv),
        ]

    for i, (x, width, height, n, fill, layers) in enumerate(stages):
        _, y = origin(i)
        parts.append(f'<g transform="matrix(1 -.46 0 1 {x} {y})">')
        # Back channels first, offset straight left on the page.
        for depth in [3 * k for k in range(layers - 1, 0, -1)]:
            parts.append(
                f'<rect x="{-depth}" y="{-depth * 0.46:.2f}" width="{width}" height="{height}" '
                f'fill="#f7fbff" stroke="#4877b2" stroke-width="1"/>'
            )
        # Front face: fill, grid, patch, then the outline on top of everything.
        parts.append(f'<rect width="{width}" height="{height}" fill="{fill}"/>')
        grid = 'stroke-opacity="0.32"'
        for j in range(1, n):
            u, v = width * j / n, height * j / n
            # Square ends: the lines stop exactly at the outline instead of crossing it.
            for a, b in (((u, 0), (u, height)), ((0, v), (width, v))):
                parts.append(
                    line([a, b], "#1f4f8f", 0.7, grid).replace('linecap="round"', 'linecap="butt"')
                )
        if i < 3:
            patch = patch_of(i)
            parts.append(line([*patch, patch[0]], "#c26630", 0.9, 'style="fill:#ffbf83"'))
        parts.append(
            f'<rect width="{width}" height="{height}" fill="none" stroke="#4877b2" stroke-width="1"/>'
        )
        parts.append("</g>")
        if i < 3:
            # The patch maps to a point on the next stage's face, at the left edge
            # of that stage's patch, so the cone feeds the next patch.
            (u0, v0), _, _, (_, v1) = patch_of(i + 1)
            end = page(i + 1, u0, (v0 + v1) / 2)
            links += [line([page(i, *corner), end], ORANGE, 0.95) for corner in patch[1:3]]
    # Connections go on top, so the next stage's channels do not hide them.
    parts.extend(links)
    # The embedding is a column of 16 square cells.
    cell, gap, top, left = 6.0, 0.9, 30.0, 204.0
    bottom = top + 16 * (cell + gap) - gap
    # Right edge of the last map's front face to the embedding.
    _, width, height = stages[3][:3]
    parts.extend(
        [
            line([page(3, width, 0), (left, top)], "#809dbf"),
            line([page(3, width, height), (left, bottom)], "#809dbf"),
        ]
    )
    # Magnitude controls saturation. Blue and orange denote opposite signs.
    assert z.shape == (16,)
    for j, value in enumerate(z / np.abs(z).max()):
        color = BLUE if value > 0 else ORANGE
        parts.append(
            f'<rect x="{left}" y="{top + (cell + gap) * j:.1f}" width="{cell}" height="{cell}" rx="0.6" '
            f'fill="{color}" opacity="{0.20 + 0.80 * abs(value):.3f}"/>'
        )
    parts.append(math(left + cell / 2, bottom + 14, "z", anchor="middle"))
    save("features", parts)


def state(Q, k):
    parts = [line([(15, 85), (201, 85)], "#b4bfce"), line([(109, 8), (109, 163)], "#b4bfce")]
    scale = 73 / np.abs(Q[k]).max()
    indices = np.argsort(np.linalg.norm(Q.std(axis=1), axis=1))
    for j in indices[::9]:
        pts = Q[j] * [scale, -scale] + [109, 85]
        if np.max(abs(pts[:, 1] - 85)) < 79:
            parts.append(line(pts, "#b6ceea", 1.3))
    pts = Q[k] * [scale, -scale] + [109, 85]
    parts.append(line(pts, BLUE, 2.1))
    for x, y in pts[::4]:
        parts.append(circle(x, y, 2, BLUE))
    parts.extend(
        [
            circle(*pts[0], 4.7, "#fff"),
            circle(*pts[0], 3.7, ORANGE),
            math(192, 75, "q_0"),
            math(155, 16, "q_1"),
        ]
    )
    save("state", parts)


def forecast(q):
    spec = json.loads((OUT.parent / "models/lv.json").read_text())
    path = [q[0]]
    for _ in range(spec["steps"]):
        delta = spec["matrix"] @ path[-1] + spec["bias"]
        delta[0] = np.sin(delta[0])
        path.append(path[-1] + delta)
    scale = 56 / np.abs(path).max()
    parts = [
        line([(9, 17), (9, 149), (210, 149)], "#9aacc2"),
        line([(9, 84), (210, 84)], "#c2cdda", 1, 'stroke-dasharray="3 3"'),
    ]
    for j, color in enumerate([BLUE, ORANGE]):
        pts = np.column_stack([np.linspace(9, 210, len(path)), 84 - scale * np.array(path)[:, j]])
        parts.append(line(pts, color, 2.6))
        for x, y in zip(pts[:, 0], 84 - scale * q[::4, j], strict=True):
            parts.append(circle(x, y, 2.6, color, 'stroke="white" stroke-width="0.9"'))
    parts.append(math(205, 165, "t"))
    save("forecast", parts)


def dimension_curves():
    """Compare the reported configurations on the same logarithmic error scale."""
    sweep = DATA.parents[1]
    with (sweep / "dimensions.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (sweep / "selection.csv").open() as f:
        choices = list(csv.DictReader(f))

    def x(m):
        return 69 + (m - 1) * 41

    def y(error):
        return 18 - 58 * np.log10(error)

    for choice in choices:
        system = choice["system"]
        case = f"{system}-ctx{choice['context']}"
        errors = {int(r["width"]): float(r["nmse"]) for r in rows if r["case"] == case}
        cutoff = float(choice["cutoff"])
        selected = int(choice["width"])
        assert sorted(errors) == list(range(1, 9))
        assert selected == min(m for m, error in errors.items() if error <= cutoff)
        parts = ['<g font-family="Arial,sans-serif" fill="#44556b" font-size="14">']
        for tick, label in [(1, "10⁰"), (0.1, "10⁻¹"), (0.01, "10⁻²"), (0.001, "10⁻³")]:
            parts.append(line([(x(1), y(tick)), (x(8), y(tick))], "#dde5ef"))
            parts.append(text(59, y(tick) + 5, label, 'text-anchor="end"'))
        parts.append(
            text(14, 105, "Validation NMSE", 'transform="rotate(-90 14 105)" text-anchor="middle"')
        )
        parts.append(text(212, 238, "State dimension", 'text-anchor="middle"'))
        for m in sorted(errors):
            parts.append(line([(x(m), y(1)), (x(m), y(0.001))], "#dde5ef"))
        parts.append(line([(x(m), y(errors[m])) for m in sorted(errors)], BLUE, 2.5))
        for m, error in errors.items():
            parts.append(text(x(m), 214, str(m), 'text-anchor="middle"'))
            parts.append(circle(x(m), y(error), 3.8, BLUE))
        cx, cy = x(selected), y(errors[selected])
        parts.append(circle(cx, cy, 8, "white"))
        parts.append(circle(cx, cy, 6, ORANGE))
        parts.append("</g>")
        save(f"{system}_dimension", parts, 370, 245)


def curves():
    with (DATA / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    for system, low in [("lotka_volterra", 0.996), ("projectile_motion", 0.94)]:
        parts = []
        for i in range(5):
            y = 15 + i * 39
            parts.extend(
                [
                    line([(51, y), (407, y)], "#dde5ef"),
                    text(43, y + 4, f"{1 - (1 - low) * i / 4:.3f}", 'text-anchor="end"'),
                ]
            )

        def tx(frame):
            return 51 + (frame - 4) / 112 * 356

        for frame in [4, 32, 60, 88, 116]:
            parts.append(text(tx(frame), 191, str(frame), 'text-anchor="middle"'))
        for method, color, dash in [
            ("Affine predictor", ORANGE, 'stroke-dasharray="6 5"'),
            ("Direct PySR", BLUE, ""),
        ]:
            pts = [
                (tx(int(r["frames"])), 15 + (1 - float(r["r2"])) / (1 - low) * 156)
                for r in rows
                if r["system"] == system and r["model"] == method
            ]
            parts.append(line(pts, color, 2.2, dash))
            parts.append(circle(*pts[-1], 3, color))
        parts.append(text(229, 212, "Frames ahead", 'text-anchor="middle"'))
        save(
            system,
            ['<g font-family="Arial,sans-serif" fill="#44556b" font-size="13">', *parts, "</g>"],
            422,
            219,
        )


def interventions():
    data = json.loads((OUT.parents[1] / "edits.json").read_text())
    opened = '<g font-family="Arial,sans-serif" fill="#44556b" font-size="13">'
    parts = [opened]
    for i in range(-2, 3):
        y = 116 - 47 * i
        parts.extend(
            [
                line([(62, y), (395, y)], "#b5c3d6" if i == 0 else "#e2e8ef"),
                text(54, y + 4, f"{i * 0.05:.2f}", 'text-anchor="end"'),
            ]
        )
    for i in range(6):
        x = 62 + i * 63
        parts.append(text(x, 229, f"{i * 0.02:.2f}", 'text-anchor="middle"'))
    parts.extend(
        [
            text(226, 250, "Δq₀"),
            text(12, 116, "Δq₁", 'transform="rotate(-90 12 116)" text-anchor="middle"'),
            '<g opacity=".45">',
        ]
    )
    for x, y, i in data["effects"]:
        parts.append(circle(62 + x * 3150, 116 - y * 940, 2.4, [BLUE, ORANGE][i]))
    parts.extend(
        [
            "</g>",
            text(95, 65, "Orange dots", f'fill="{ORANGE}"'),
            text(306, 178, "Blue dots", f'fill="{BLUE}"'),
            "</g>",
        ]
    )
    save("particles", parts, 422, 260)
    parts = [opened]
    for i in range(-2, 3):
        y = 116 - i * 47
        parts.extend(
            [
                line([(54, y), (405, y)], "#b5c3d6" if i == 0 else "#e2e8ef"),
                text(46, y + 4, f"{i / 2:.1f}", 'text-anchor="end"'),
            ]
        )
    for j, color in enumerate([BLUE, ORANGE]):
        pts = [(x, 116 - 94 * data["modes"][i][j]) for i, x in enumerate([90, 355])]
        parts.append(line(pts, color, 2.5))
        for x, y in pts:
            parts.append(circle(x, y, 5, color))
    parts.extend(
        [
            text(90, 229, "Earlier frame", 'text-anchor="middle"'),
            text(355, 229, "Later frame", 'text-anchor="middle"'),
            text(222, 39, "Shared shift", f'text-anchor="middle" fill="{ORANGE}"'),
            text(254, 138, "Relative shift", f'fill="{BLUE}"'),
            text(12, 116, "Shift weight", 'transform="rotate(-90 12 116)" text-anchor="middle"'),
            "</g>",
        ]
    )
    save("shifts", parts, 422, 260)


def overview():
    """Combine the four website panels into one self-contained README figure."""
    panels = [
        ("video", "Input video"),
        ("features", "Visual encoder"),
        ("state", "Predictive state"),
        ("forecast", "Symbolic forecast"),
    ]
    parts = ['<rect width="100%" height="100%" rx="14" fill="white"/>']
    for i, (name, label) in enumerate(panels):
        x = 14 + i * 278
        panel = (OUT / f"{name}.svg").read_text().strip()
        parts.append(panel.replace("<svg ", f'<svg x="{x}" y="15" width="220" height="170" ', 1))
        parts.append(
            f'<text x="{x + 110}" y="214" text-anchor="middle" font-family="system-ui,sans-serif" '
            f'font-size="20" font-weight="600">{label}</text>'
        )
        if i:
            parts.append(
                f'<path d="M{x - 46} 100h34m-8 -8 8 8-8 8" stroke="#71839a" stroke-width="2.5" '
                'stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
            )
    save("overview", parts, 1082, 236)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    use_katex_fonts()
    info = json.loads((DATA / "frozen.json").read_text())["systems"]["lotka_volterra"]
    folder = Path(info["run"])
    cache = Path(yaml.safe_load((folder / "config.yaml").read_text())["data"]["cache"])
    batch = load_file(cache / "val.safetensors")
    model = PredictiveAutoencoder.load_from_checkpoint(
        folder / "checkpoints/best.ckpt", map_location="cpu", weights_only=True
    ).eval()
    Q = model(batch["latents"][:, 8:].float()).double().numpy()
    # Use one outer orbit to show the distribution of smaller orbits behind it.
    k = np.linalg.norm(Q.std(axis=1), axis=1).argsort()[int(0.88 * len(Q))]
    video_id = int(batch["trajectory_id"][k])
    print("Lotka–Volterra validation video", video_id)
    frames = lance.dataset("data/lotka_volterra/frames.lance")
    raw = frames.take([video_id * 128 + t for t in (0, 4, 8)], columns=["image"])["image"]
    images = [np.asarray(Image.open(BytesIO(img.as_py())).convert("RGB")) for img in raw]
    video(images)
    features(batch["latents"][k, 8].float().numpy())
    state(Q, k)
    forecast(Q[k, :117])
    overview()
    dimension_curves()
    curves()
    interventions()


if __name__ == "__main__":
    main()
