"""Draw the two method diagrams using one validation clip and both trained predictors."""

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

from pixels_to_equations.models.predictors import MLPPredictor
from pixels_to_equations.models.reduction import PredictiveAutoencoder

OUT = Path(__file__).parent / "public/figures"
BLUE, ORANGE, INK, SLATE = "#235bb6", "#e07536", "#243951", "#627891"


LOSS = "#ac5022"


def math_path(tex, size):
    """Outline math in the site's KaTeX fonts so an SVG also works as a standalone image."""
    glyphs = TextPath((0, 0), f"${tex}$", size=size)
    bounds = glyphs.get_extents()
    commands = {
        VectorPath.MOVETO: "M",
        VectorPath.LINETO: "L",
        VectorPath.CURVE3: "Q",
        VectorPath.CURVE4: "C",
        VectorPath.CLOSEPOLY: "Z",
    }
    parts = []
    for points, command in glyphs.iter_segments(simplify=False):
        coords = "" if command == VectorPath.CLOSEPOLY else " ".join(f"{n:.2f}" for n in points)
        parts.append(commands[command] + coords)
    return "".join(parts), (bounds.x0 + bounds.x1) / 2


@torch.inference_mode()
def example():
    data = Path("outputs/evaluation/unified/affine/2192847/symbolic/test")
    run = Path(
        json.loads((data / "frozen.json").read_text())["systems"]["projectile_motion"]["run"]
    )
    cache = Path(yaml.safe_load((run / "config.yaml").read_text())["data"]["cache"])
    batch = load_file(cache / "val.safetensors")
    video = 16
    i = (batch["trajectory_id"] == video).nonzero().item()
    times = [0, 4, 8]
    assert batch["frame_id"][times].tolist() == times
    z = batch["latents"][i, times].float()
    # Locate the blue spot directly in each input image for a scalable schematic.
    frames = lance.dataset("data/projectile_motion/frames.lance")
    rows = frames.take([batch["latents"].size(1) * video + t for t in times]).to_pylist()
    assert [(r["trajectory_id"], r["frame_id"]) for r in rows] == [(video, t) for t in times]
    centers = []
    for row in rows:
        image = np.asarray(Image.open(BytesIO(row["image"])).convert("RGB"))
        weight = 255.0 - image[..., 0]
        y, x = np.indices(weight.shape) + 0.5
        centers.append(
            (
                np.average(x, weights=weight) / image.shape[1],
                np.average(y, weights=weight) / image.shape[0],
            )
        )

    jepa = cache.parents[1]
    config = yaml.safe_load((jepa / "config.yaml").read_text())
    predictor = MLPPredictor(**config["model"]["predictor"]["init_args"]).eval()
    weights = torch.load(jepa / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    predictor.load_state_dict(
        {
            k.removeprefix("predictor."): v
            for k, v in weights["state_dict"].items()
            if k.startswith("predictor.")
        }
    )
    predicted = predictor(z[:2].flatten())
    ae = PredictiveAutoencoder.load_from_checkpoint(
        run / "checkpoints/best.ckpt", map_location="cpu", weights_only=True
    ).eval()
    state = ae(z[:2].reshape(1, -1))
    future, decoded = ae.decode_rollout(state, 1)
    q = torch.cat([state, future[:, 0]])
    decoded = decoded.reshape(2, 2, 16)
    # Share a color scale for the same embedding space across both figures.
    scale = max(x.abs().max().item() for x in [z, predicted, decoded])
    return centers, z / scale, predicted / scale, q / q.abs().max(), decoded / scale


class Diagram:
    def __init__(self, mobile):
        self.mobile = mobile
        self.width = 400 if mobile else 760
        self.strip = 72 if mobile else 128
        self.parts = []

    def save(self, name, height):
        header = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height}"
          fill="{INK}" font-family="Arial, sans-serif" font-size="{14 if self.mobile else 16}"
          text-anchor="middle">
          <defs><marker id="tip" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
          <path d="M0 0L6 3L0 6Z" fill="{SLATE}"/></marker></defs>"""
        suffix = "-compact" if self.mobile else ""
        (OUT / f"{name}{suffix}.svg").write_text("\n".join([header, *self.parts, "</svg>"]))

    def label(self, x, y, value, color=INK):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="600">{value}</text>')

    def math(self, x, baseline, tex, color=INK, size=20):
        d, center = math_path(tex, size)
        self.parts.append(
            f'<path transform="translate({x - center:.2f} {baseline}) scale(1 -1)" '
            f'fill="{color}" aria-label="{tex}" d="{d}"/>'
        )

    def path(self, d, loss=False):
        style = (
            f'stroke="{ORANGE}" stroke-dasharray="4 4"'
            if loss
            else f'stroke="{SLATE}" marker-end="url(#tip)"'
        )
        self.parts.append(f'<path d="{d}" {style} fill="none" stroke-width="1.5"/>')

    def arrow(self, x, end, y):
        self.path(f"M{x} {y}H{end}")

    def cell(self, n):
        """Side of one square cell in a vector of n values (one unit of gap between cells)."""
        width = self.strip if n == 16 else self.strip * 0.62
        return width / n - 1

    def vector(self, x, y, values):
        # A latent vector is a row of square cells: sign by color, magnitude by opacity.
        n = len(values)
        size = self.cell(n)
        width = n * (size + 1)
        for i, v in enumerate(values.tolist()):
            self.parts.append(
                f'<rect x="{x - width / 2 + i * (size + 1):.2f}" y="{y - size / 2:.2f}" width="{size:.2f}" '
                f'height="{size:.2f}" rx="1" fill="{BLUE if v > 0 else ORANGE}" opacity="{0.14 + 0.86 * abs(v):.3f}"/>'
            )

    def layer(self, x, y, symbol, decoder=False):
        w = 17 if self.mobile else 34
        a, b = (13, 30) if decoder else (30, 13)
        self.parts.append(
            f'<path d="M{x - w} {y - a}L{x + w} {y - b}V{y + b}L{x - w} {y + a}Z" '
            f'fill="#eaf2ff" stroke="{BLUE}" stroke-width="1.5" stroke-linejoin="round"/>'
        )
        self.math(x, y + 7, symbol, BLUE)

    def jepa(self, frames, z, predicted):
        f, e, h, p, out = (27, 96, 174, 265, 342) if self.mobile else (48, 182, 337, 500, 679)
        size = 50 if self.mobile else 66
        layer = 17 if self.mobile else 34
        half = self.strip / 2
        for x, word in zip(
            [f, e, h, p, out], ["Frames", "Encoder", "Features", "Predictor", "Next step"]
        ):
            self.label(x, 18, word)
        for i, y in enumerate([69, 150, 252]):
            x, y_image = frames[i]
            self.parts.append(
                f'<rect x="{f - size / 2}" y="{y - size / 2}" width="{size}" height="{size}" rx="3" '
                f'fill="white" stroke="#90a5bc" stroke-width="1.25"/>'
                f'<circle cx="{f + size * (x - 0.5):.2f}" cy="{y + size * (y_image - 0.5):.2f}" '
                f'r="{size / 16:.2f}" fill="{BLUE}"/>'
            )
            self.arrow(f + size / 2 + 5, e - layer - 4, y)
            self.layer(e, y, "E")
            self.arrow(e + layer + 4, h - half - 4, y)
            self.vector(h, y, z[i])
            self.math(h, y - self.cell(16) / 2 - 11, ["z_{t{-}1}", "z_t", "z_{t{+}1}"][i])
        self.parts.append(
            f'<path d="M0 199H{p - 8 if self.mobile else p + 20}" stroke="#c6d3e2" stroke-dasharray="4 4"/>'
        )
        w = 22 if self.mobile else 38
        # Leave space for the arrowheads beyond the bends, including on narrow screens.
        start, end = h + half + 4, p - w - 4
        run = 11 if self.mobile else 21
        for y, target in [(69, 99), (150, 121)]:
            bend = end - run
            self.path(f"M{start} {y}C{bend} {y} {start} {target} {bend} {target}H{end}")
        self.parts.append(
            f'<rect x="{p - w}" y="85" width="{w * 2}" height="50" rx="6" fill="#eaf2ff" stroke="{BLUE}" stroke-width="1.5"/>'
        )
        self.math(p, 117, "P", BLUE)
        self.arrow(p + w + 4, out - half - 4, 110)
        self.vector(out, 110, predicted)
        self.label(out, 56, "Predicted", BLUE)
        self.math(out, 84, r"\hat{z}_{t{+}1}", BLUE)
        self.path(f"M{out} 125V149")
        self.path(f"M{start} 252H{out - 14}Q{out} 252 {out} 238V211")
        self.label(out, 166, "Prediction error", LOSS)
        self.math(
            out,
            197,
            r"\Vert\hat{z}_{t{+}1}-z_{t{+}1}\Vert_2^2",
            LOSS,
            17 if self.mobile else 19,
        )
        self.save("jepa", 294)

    def autoencoder(self, z, q, decoded):
        x, c, mid, d, out = (41, 128, 200, 272, 359) if self.mobile else (81, 232, 380, 528, 679)
        w = 17 if self.mobile else 34
        half = self.strip / 2
        for a, word in zip(
            [x, c, mid, d, out],
            [
                "History",
                "Encoder",
                "State",
                "Decoder",
                "Rebuilt" if self.mobile else "Reconstruction",
            ],
        ):
            self.label(a, 18, word)
        for i, y in enumerate([74, 221]):
            # Two stacked rows of squares for the two frames of the history.
            gap = self.cell(16) / 2 + 1.5
            for j, dy in enumerate([-gap, gap]):
                self.vector(x, y + dy, z[i + j])
                self.vector(out, y + dy, decoded[i, j])
            self.vector(mid, y, q[i])
            self.math(mid, y - self.cell(4) / 2 - 11, "q_t" if not i else r"\hat{q}_{t{+}1}")
            self.layer(d, y, "D", True)
            self.arrow(mid + half * 0.62 + 4, d - w - 4, y)
            self.arrow(d + w + 4, out - half - 4, y)
        self.layer(c, 74, "C")
        self.arrow(x + half + 4, c - w - 4, 74)
        self.arrow(c + w + 4, mid - half * 0.62 - 4, 74)
        self.path(f"M{mid} 91V112")
        self.parts.append(
            f'<rect x="{mid - 45}" y="116" width="90" height="35" rx="5" fill="#eaf2ff" stroke="{BLUE}" stroke-width="1.5"/>'
        )
        self.math(mid, 139, "Aq_t + b", BLUE)
        self.path(f"M{mid} 155V176")
        self.label(mid - 102 if self.mobile else mid - 129, 139, "Affine predictor", BLUE)
        self.label(x, 184, "Observed", BLUE)
        self.label(out, 184, "Predicted", BLUE)
        gap = 100 if self.mobile else 114
        self.path(f"M{x} 248V284H{mid - gap} M{mid + gap} 284H{out}V248", loss=True)
        self.label(mid, 261, "Prediction error", LOSS)
        self.math(
            mid,
            291,
            r"\Vert D(\hat{q}_{t{+}1})-[z_t,z_{t{+}1}]\Vert_2^2",
            LOSS,
            17 if self.mobile else 19,
        )
        self.save("autoencoder", 306)


if __name__ == "__main__":
    for font in [
        "KaTeX_Main-Regular.ttf",
        "KaTeX_Math-Italic.ttf",
        "KaTeX_Caligraphic-Regular.ttf",
    ]:
        font_manager.fontManager.addfont(OUT.parent / "vendor/fonts" / font)
    mpl.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": "KaTeX_Main",
            "mathtext.cal": "KaTeX_Caligraphic",
            "mathtext.it": "KaTeX_Math:italic",
            "mathtext.fallback": "cm",
        }
    )
    frames, z, predicted, q, decoded = example()
    for compact in [False, True]:
        Diagram(compact).jepa(frames, z, predicted)
        Diagram(compact).autoencoder(z, q, decoded)
