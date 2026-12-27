"""Export inference-only ONNX files, learned updates and antialiased sprites from the repo root."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml
from PIL import Image, ImageDraw

from pixels_to_equations.models.encoders import CNNEncoder
from pixels_to_equations.models.reduction import PredictiveAutoencoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website/public/models"
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_symbolic import parse_increments


def load(info):
    folder = ROOT / info["run"]
    params = yaml.safe_load((folder / "config.yaml").read_text())["data"]
    cache = ROOT / params["cache"]
    meta = json.loads((cache / "metadata.json").read_text())
    run = cache.parents[1]
    path = run / "checkpoints/last.ckpt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
    model = CNNEncoder(
        **yaml.safe_load((run / "config.yaml").read_text())["model"]["encoder"]["init_args"]
    )
    weights = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
    model.load_state_dict({k[8:]: v for k, v in weights.items() if k.startswith("encoder.")})
    reducer = PredictiveAutoencoder.load_from_checkpoint(
        folder / "checkpoints/best.ckpt", weights_only=True, map_location="cpu"
    )
    return Inference(model, reducer).eval(), meta["dataset"]["config"]["renderer"]


class SpatialGroupNorm(torch.nn.Module):
    """Split long fp32 reductions over nearly uniform white backgrounds into short rows."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        n, _, h, w = x.shape
        grouped = x.reshape(n, self.layer.num_groups, -1, h, w)

        def mean(v):
            return v.mean(-1, keepdim=True).mean(-2, keepdim=True).mean(-3, keepdim=True)

        centered = grouped - mean(grouped)
        z = centered / torch.sqrt(mean(centered.square()) + self.layer.eps)
        return z.reshape_as(x) * self.layer.weight[:, None, None] + self.layer.bias[:, None, None]


class Inference(torch.nn.Module):
    def __init__(self, encoder, reducer):
        super().__init__()
        self.encoder = encoder
        self.reducer = reducer

    def forward(self, images):
        z = self.encoder(images)
        return z, self.reducer(z.reshape(1, -1))


def atlas(cfg):
    # Pre-render the 16 subpixel phases using the same PIL rasterizer as training.
    radius = cfg.get("dot_radius", cfg.get("radius")) * 4
    colors = [cfg["color"]] if "color" in cfg else [cfg["prey_color"], cfg["predator_color"]]
    result = []
    for color in colors:
        for dy in range(4):
            for dx in range(4):
                x, y = 32 + dx, 32 + dy
                im = Image.new("RGB", (68, 68), "white")
                ImageDraw.Draw(im).ellipse(
                    [x - radius, y - radius, x + radius, y + radius], fill=tuple(color)
                )
                result.append(np.asarray(im.resize((17, 17), Image.Resampling.LANCZOS)))
    return np.stack(result).tobytes()


def coordinate_systems(info, ground, matrix, bias):
    """Express one fitted map in the notebook's simplified and visually grounded bases."""
    basis = np.asarray(ground["B"])
    origin = np.asarray(ground["origin"])
    inverse = np.linalg.inv(basis)
    n = len(origin)
    if info["modal"]["available"]:
        modal = info["modal"]
        transform = np.asarray(modal["coordinate_matrix"])
        offset = np.asarray(modal["offset"])
        transition = np.asarray(modal["transition"])
        intercept = np.asarray(modal["bias"])
        np.testing.assert_allclose(
            transform @ (matrix + np.eye(n)), transition @ transform, atol=1e-12
        )
        np.testing.assert_allclose(
            transform @ bias + offset, transition @ offset + intercept, atol=1e-12
        )
        simplified = {k: modal[k] for k in ("coordinate_matrix", "offset", "transition", "bias")}
        grounded = {
            "matrix": (inverse @ matrix @ basis).tolist(),
            "bias": (inverse @ (matrix @ origin + bias)).tolist(),
        }
    else:
        # Only the first LV increment goes through a sine. Center before mixing the two.
        np.testing.assert_allclose(origin, info["centered"]["center"], atol=1e-12)
        np.testing.assert_allclose(matrix @ origin + bias, 0, atol=1e-12)
        simplified = {
            "coordinate_matrix": np.eye(n).tolist(),
            "offset": (-origin).tolist(),
            "transition": [[1, 0], [matrix[1, 0], 1 + matrix[1, 1]]],
            "bias": [0, 0],
            "sine": (-matrix[0]).tolist(),
            "amplitude": [-1, 0],
        }
        grounded = {
            "matrix": np.outer(inverse[:, 1], matrix[1] @ basis).tolist(),
            "bias": [0, 0],
            "sine": (matrix[0] @ basis).tolist(),
            "amplitude": inverse[:, 0].tolist(),
        }
    return {"simplified": simplified, "grounded": grounded}


def main():
    frozen = json.loads(
        (ROOT / "outputs/evaluation/unified/affine/2192847/symbolic/test/frozen.json").read_text()
    )
    grounding = json.loads((ROOT / "website/grounding.json").read_text())
    OUT.mkdir(exist_ok=True, parents=True)
    for key, name in [("lv", "lotka_volterra"), ("pm", "projectile_motion")]:
        info = frozen["systems"][name]
        model, cfg = load(info)
        for i, layer in enumerate(model.encoder.network):
            if isinstance(layer, torch.nn.GroupNorm):
                model.encoder.network[i] = SpatialGroupNorm(layer)
        file = OUT / f"{key}.onnx"
        torch.onnx.export(
            model,
            torch.ones(info["context"], 3, 112, 112),
            file,
            input_names=["images"],
            output_names=["z", "q"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(file))
        (OUT / f"{key}.rgb").write_bytes(atlas(cfg))
        _, delta = parse_increments(info["increments"], info["width"])
        # The first LV increment is a sine of an affine form. Recover its argument at the origin and basis.
        probes = np.vstack([np.zeros(info["width"]), np.eye(info["width"])])
        values = delta(probes)
        if key == "lv":
            values[:, 0] = np.arcsin(values[:, 0])
        matrix = (values[1:] - values[0]).T
        x = np.random.default_rng(42).standard_normal((100, info["width"]))
        check = x @ matrix.T + values[0]
        if key == "lv":
            check[:, 0] = np.sin(check[:, 0])
        np.testing.assert_allclose(check, delta(x), atol=1e-12)
        payload = {
            "matrix": matrix.tolist(),
            "bias": values[0].tolist(),
            "steps": info["horizon"],
            "skip": info["skip"],
            "inverse": np.linalg.inv(grounding[key]["B"]).tolist(),
            "origin": grounding[key]["origin"],
            **coordinate_systems(info, grounding[key], matrix, values[0]),
        }
        (OUT / f"{key}.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(name, file.stat().st_size)


if __name__ == "__main__":
    main()
