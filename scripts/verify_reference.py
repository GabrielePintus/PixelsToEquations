"""Reproduce the two reported test curves from observed reduced states on CPU."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pixels_to_equations.artifacts import verify
from pixels_to_equations.discovery.holdout import paired_endpoint_intervals, transformed_forecast
from pixels_to_equations.discovery.rollout import parse_increments, rollout


def replay(root):
    for name, digest in json.loads((root / "sha256.json").read_text()).items():
        verify(root / name, digest)
    equations = json.loads((root / "selected.json").read_text())
    curves = pd.read_csv(root / "curves.csv")
    scores = pd.read_csv(root / "scores.csv").set_index(["system", "model"])
    paired = pd.read_csv(root / "paired.csv").set_index("system")
    for system, info in equations.items():
        with np.load(root / f"{system}.npz", allow_pickle=False) as data:
            states, families = data["states"], data["families"]
            weight, bias = torch.from_numpy(data["weight"]), torch.from_numpy(data["bias"])

        def affine(q, weight=weight, bias=bias):
            x = torch.from_numpy(q).float()
            return torch.nn.functional.linear(x, weight, bias).double().numpy()

        initial, target = states[:, 0], states[:, 1:]
        _, delta = parse_increments(info["increments"], info["width"])
        baseline, direct = [rollout(fn, initial, info["horizon"]) for fn in (affine, delta)]
        transformed = transformed_forecast(info, initial)
        np.testing.assert_allclose(transformed, direct, atol=1e-9, rtol=0)
        for label, prediction in [("Affine predictor", baseline), ("Direct PySR", direct)]:
            reference = curves[(curves.system == system) & (curves.model == label)]
            r2 = (1 - ((prediction - target) ** 2).mean(0) / target.var(0)).mean(1)
            np.testing.assert_array_equal(
                reference.frames, info["skip"] * np.arange(1, len(r2) + 1)
            )
            np.testing.assert_allclose(r2, reference.r2, atol=1e-6, rtol=0)
            reported = scores.loc[(system, label)]
            np.testing.assert_allclose(
                [r2.mean(), r2[-1]], [reported.mean_r2, reported.endpoint_r2], atol=1e-6, rtol=0
            )
            print(
                f"{system:20} {label:18} R² = {r2[-1]:.6f} at +{reference.frames.iloc[-1]} frames"
            )
        ci = paired_endpoint_intervals(target[:, -1], baseline[:, -1], direct[:, -1], families)
        np.testing.assert_allclose(ci[2], paired.loc[system, ["lower", "upper"]], atol=1e-6, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay(Path(__file__).resolve().parents[1] / "reference")
