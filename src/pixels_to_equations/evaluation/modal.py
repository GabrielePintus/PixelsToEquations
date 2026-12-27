"""Automatic real modal coordinates for affine discrete maps. NumPy, SciPy, SymPy only."""

from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.linalg import eigh


@dataclass(frozen=True)
class ModalMap:
    """Affine coordinates s = T q + offset, ordered (r₁, v₁, …), with s' = B s + c."""

    T: np.ndarray
    offset: np.ndarray
    B: np.ndarray
    c: np.ndarray
    residual: float

    def equations(self):
        """Return the full symbolic update for each pair, in rollout order."""
        for i in range(len(self.c) // 2):
            r, v = sp.symbols(f"r{i + 1} v{i + 1}")
            j = 2 * i + 1
            yield r + v, self.B[j, j - 1] * r + self.B[j, j] * v + self.c[j]

    def rollout(self, initial, horizon):
        """Advance a batch in modal coordinates and return forecasts in the original basis."""
        s = initial @ self.T.T + self.offset
        states = []
        for _ in range(horizon):
            s = s @ self.B.T + self.c
            states.append(s)
        centered = np.stack(states, axis=1) - self.offset
        flat = centered.reshape(-1, self.T.shape[0])
        return np.linalg.solve(self.T, flat.T).T.reshape(centered.shape)


def _direction(U, N):
    """Minimize the 2-norm condition number of [p.T; p.T N] on one plane."""
    D = U.T @ N @ U
    # In the orthonormal plane basis, rows are w.T and w.T D. Maximize
    # |det| / Frobenius norm squared = 1/(cond + 1/cond) via a Rayleigh quotient.
    J = np.array([[0.0, 1.0], [-1.0, 0.0]])
    S = J @ D.T
    vals, vecs = eigh((S + S.T) / 2, np.eye(2) + D @ D.T)
    if abs(vals[1] - vals[0]) <= 1e-13:
        # Equivalent directions. Deterministic tie break using a projected coordinate axis.
        w = U[np.argmax(np.sum(U * U, axis=1))]
    else:
        w = vecs[:, np.argmax(np.abs(vals))]
    p = U @ w
    p /= np.linalg.norm(p)
    return p if p[np.argmax(abs(p))] > 0 else -p


def modal_form(updates, variables, max_cond=1e6, atol=1e-10, *, pair_real=False):
    """Write an affine update as independent coordinate/displacement pairs.

    Conjugate eigenvalues define real planes. With pair_real, two remaining
    distinct real eigenvalues may also share a plane. Decline ambiguous
    pairings and unsafe basis changes by returning (None, reason).
    """
    f = sp.Matrix(updates)
    n = len(variables)
    if f.shape != (n, 1) or not n:
        raise ValueError("Expected one update per coordinate")
    jac = f.jacobian(variables).applyfunc(sp.simplify)
    bias = f.subs(dict.fromkeys(variables, 0))
    if jac.free_symbols or bias.free_symbols:
        return None, "non-affine or unresolved coefficients"
    residual = f - jac * sp.Matrix(variables) - bias
    if any(sp.simplify(r) != 0 for r in residual):
        return None, "affine identity failed"
    if any(x.is_real is not True for x in (*jac, *bias)):
        return None, "expected real coefficients"
    A = np.asarray(jac, float)
    b = np.asarray(bias, float).ravel()
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        return None, "nonfinite coefficients"
    N = A - np.eye(n)
    eig, V = np.linalg.eig(A.T)
    tol = 1e-9 * max(1.0, np.linalg.norm(A, 2))
    real = np.flatnonzero(eig.imag == 0)
    if (len(real) and not pair_real) or np.any((eig.imag != 0) & (abs(eig.imag) <= tol)):
        return None, "real or unresolved modes"
    if len(real) not in (0, 2):
        return None, "real modes do not form a unique pair"
    dist = np.abs(eig[:, None] - eig[None, :])
    np.fill_diagonal(dist, np.inf)
    if dist.min() < tol:
        return None, "repeated eigenvalues"
    indices = sorted(np.where(eig.imag > 0)[0], key=lambda j: -np.angle(eig[j]))
    if len(real) + 2 * len(indices) != n:
        return None, "incomplete conjugate pairs"
    planes = []
    if len(real):
        planes.append(V[:, real[np.argsort(eig[real].real)]].real)
    planes.extend(np.column_stack((V[:, j].real, V[:, j].imag)) for j in indices)
    T, B = np.zeros_like(A), np.zeros_like(A)
    offset, c = np.zeros(n), np.zeros(n)
    for i, plane in enumerate(planes):
        U = np.linalg.qr(plane)[0]
        p = _direction(U, N)
        k = 2 * i
        T[k], T[k + 1] = p, p @ N
        offset[k + 1] = p @ b
        # Cayley-Hamilton gives the same displacement recurrence for both
        # kinds of plane. Here D represents N = A-I restricted to that plane.
        D = U.T @ N @ U
        trace = np.trace(D)
        B[k, k : k + 2] = [1.0, 1.0]
        B[k + 1, k : k + 2] = [-np.linalg.det(D), 1 + trace]
        c[k + 1] = p @ N @ b - trace * (p @ b)
    if np.linalg.cond(T) > max_cond:
        return None, "ill-conditioned transformation"
    err = max(np.max(abs(T @ A - B @ T)), np.max(abs(T @ b + offset - B @ offset - c)))
    if not np.isfinite(err) or err > atol:
        return None, "failed affine equivalence test"
    return ModalMap(T, offset, B, c, err), "ok"
