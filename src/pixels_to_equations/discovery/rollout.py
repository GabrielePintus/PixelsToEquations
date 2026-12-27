"""Replay simultaneous symbolic updates and score autonomous forecasts."""

import re

import numpy as np
import sympy as sp
import torch

from .symbolic import HORIZON


def parse_increments(equation, width):
    """PySR template variables #1,...,#M refer to the current predicted state."""
    names = [f"q{i}" for i in range(width)]
    parts = dict(s.strip().split(" = ", 1) for s in equation.split(";"))
    expr = [
        sp.sympify(re.sub(r"#(\d+)", lambda m: names[int(m[1]) - 1], parts[f"d{i}"]))
        for i in range(width)
    ]
    fn = sp.lambdify(sp.symbols(names), expr, modules="numpy")

    def increments(q):
        return np.column_stack([np.broadcast_to(z, len(q)) for z in fn(*q.T)])

    return expr, increments


def rollout(delta, initial, horizon=HORIZON):
    q = initial
    values = []
    for _ in range(horizon):
        q = q + delta(q)
        values.append(q)
    return np.stack(values, axis=1)


def validated_map(row, method, x, target):
    expr, delta = parse_increments(row.equation, x.shape[-1])
    fitted = rollout(delta, x, target.shape[1]) if method == "direct" else delta(x)[:, None]
    np.testing.assert_allclose(np.mean((fitted - target) ** 2), row.loss, rtol=2e-5, atol=1e-12)
    return expr, delta


def metrics(forecast, observed, frames, model, variance):
    # Equal weight for each coordinate, as in the two original notebooks.
    residual = ((forecast - observed) ** 2).mean(axis=0)
    r2 = (1 - residual / observed.var(axis=0)).mean(axis=-1)
    decoded = model.decoder(torch.from_numpy(forecast).float()).numpy()[..., -frames.shape[-1] :]
    nmse = ((decoded - frames) ** 2).mean(axis=(0, 2)) / variance
    return r2, nmse
