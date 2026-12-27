import numpy as np
import pytest
import sympy as sp

from pixels_to_equations.evaluation.modal import modal_form


@pytest.mark.parametrize("pair_real", [False, True])
def test_modal_rollout_preserves_coupled_affine_map(pair_real):
    rng = np.random.default_rng(42)
    rotation = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    blocks = np.array([[0.98, 0.3, 0, 0], [-0.2, 1, 0, 0], [0, 0, 1, 0.08], [0, 0, -0.02, 0.98]])
    if pair_real:
        blocks[:2, :2] = [[0.976, 0.19], [0, 0.996]]
    A = rotation @ blocks @ rotation.T
    b = rng.standard_normal(4)
    q = sp.symbols("q0:4")
    update = sp.Matrix(A) * sp.Matrix(q) + sp.Matrix(b)
    modes, reason = modal_form(update, q, pair_real=pair_real)
    assert modes is not None, reason
    assert modes.residual < 1e-12
    np.testing.assert_array_equal(modes.T, modal_form(update, q, pair_real=pair_real)[0].T)
    if pair_real:
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(modes.B[:2, :2])), [0.976, 0.996])

    x = rng.standard_normal((16, 4))
    s = x @ modes.T.T + modes.offset
    equations = list(modes.equations())
    assert len(equations) == 2
    for i, pair in enumerate(equations):
        r, v = sp.symbols(f"r{i + 1} v{i + 1}")
        assert pair[0] == r + v
        assert pair[1].free_symbols <= {r, v}
        part = slice(2 * i, 2 * i + 2)
        step = sp.lambdify((r, v), pair, "numpy")
        expected = (x @ A.T + b) @ modes.T.T + modes.offset
        np.testing.assert_allclose(
            np.column_stack(step(*s[:, part].T)), expected[:, part], atol=1e-12
        )

    predicted = modes.rollout(x, 30)
    for k in range(30):
        x = x @ A.T + b
        np.testing.assert_allclose(predicted[:, k], x, rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        (["sin(x)", "y"], "non-affine"),
        (["x + y", "y"], "real or unresolved"),
        (["x + y", "y - x", "u + v", "v - u"], "repeated"),
        (["x + 1e-7*y", "y - 1e-7*x"], "ill-conditioned"),
    ],
)
def test_modal_fallback(updates, reason):
    q = sp.symbols("x y u v")[: len(updates)]
    modes, message = modal_form([sp.sympify(s) for s in updates], q)
    assert modes is None and reason in message


def test_real_pairing_declines_multiple_possible_groupings():
    q = sp.symbols("q0:4")
    modes, reason = modal_form([v / (i + 1) for i, v in enumerate(q)], q, pair_real=True)
    assert modes is None and "unique pair" in reason
