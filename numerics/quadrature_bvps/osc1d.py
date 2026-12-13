"""Orthogonal spline collocation (OSC) of degree r in 1-D: the classical baseline for the paper.

C^1 piecewise polynomials of degree r >= 3 on the nodes, collocated at the r - 1 Gauss points of
every interval (de Boor & Swartz 1973; nodal superconvergence of order 2r - 2, global order r + 1).
Basis on an interval [x_i, x_i+1] of length h, s = (x - x_i)/h in [0, 1]:
  the cubic Hermite functions (value and slope at both ends: the shared unknowns y_i, y'_i), and
  r - 3 interior bubbles s^2 (1 - s)^2 P_k(2s - 1), k = 0 .. r - 4 (Legendre; zero value and slope
  at both ends, so the space stays C^1 with unknowns local to the interval).
Unknowns: (y_0, y'_0, y_1, y'_1, ...) then the bubble coefficients interval by interval.
Equations: the two boundary rows of swimls_bvp.bvp, then (n - 1)(r - 1) collocation rows.  The
system is square and banded; it is assembled vectorised and solved with SuperLU (COLAMD) and one
step of iterative refinement, as quadrature_bvps.sparse1d.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.polynomial import polynomial as P
from numpy.polynomial import legendre as Lg

from swimls_bvp.bvp import _bc_rows


def _local_basis(r):
    """Power coefficients (in s) of the r + 1 local basis functions: 4 Hermite, r - 3 bubbles."""
    herm = [np.array([1.0, 0, -3, 2]), np.array([0.0, 1, -2, 1]),
            np.array([0.0, 0, 3, -2]), np.array([0.0, 0, -1, 1])]
    bub = []
    s2 = P.polymul([0.0, 0, 1], P.polypow([1.0, -1], 2))          # s^2 (1 - s)^2
    for k in range(r - 3):
        leg = Lg.leg2poly(np.eye(k + 1)[k])                       # P_k(t), t = 2s - 1
        # compose P_k(2s - 1): sum_j c_j (2s - 1)^j
        comp = np.zeros(1)
        for j, cj in enumerate(leg):
            comp = P.polyadd(comp, cj * P.polypow([-1.0, 2.0], j))
        bub.append(P.polymul(s2, comp))
    out = np.zeros((r + 1, r + 1))
    for i, c in enumerate(herm + bub):
        out[i, :len(c)] = c
    return out


@dataclass
class OSCSolution:
    nodes: np.ndarray
    z: np.ndarray
    r: int
    shape: tuple
    nnz: int
    factor_nnz: int
    times: dict = field(default_factory=dict)

    @property
    def y(self):
        return self.z[0:2 * len(self.nodes):2]

    @property
    def dy(self):
        return self.z[1:2 * len(self.nodes):2]

    def _cols(self, i):
        n, r = len(self.nodes), self.r
        return np.concatenate([[2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3],
                               2 * n + i * (r - 3) + np.arange(r - 3)]).astype(int)

    def evaluate(self, X):
        X = np.atleast_1d(np.asarray(X, dtype=float))
        x, n, r = self.nodes, len(self.nodes), self.r
        i = np.clip(np.searchsorted(x, X) - 1, 0, n - 2)
        h = x[i + 1] - x[i]
        s = (X - x[i]) / h
        B = _local_basis(r)
        cols = np.stack([self._cols(k) for k in range(n - 1)])[i]          # (len(X), r + 1)
        C = self.z[cols] * _scale(r, h)
        out = []
        for d in range(3):
            V = np.stack([P.polyval(s, P.polyder(b, d) if d else b) for b in B],
                         axis=1) / h[:, None] ** d
            out.append(np.sum(V * C, axis=1))
        return out[0], out[1], out[2]


def _scale(r, h):
    """Per-basis scaling so the unknowns are y, y' (slopes carry a factor h); bubbles unscaled."""
    h = np.atleast_1d(h)
    sc = np.ones((len(h), r + 1))
    sc[:, 1] = h
    sc[:, 3] = h
    return sc


def solve_osc(prob, nodes, r=4):
    """OSC of degree r (C^1, r - 1 Gauss points per interval) for p y'' + q y' + r y = f."""
    if r < 3:
        raise ValueError("C^1 OSC needs degree r >= 3")
    t0 = time.perf_counter()
    x = np.asarray(nodes, dtype=float)
    n = len(x)
    N = 2 * n + (n - 1) * (r - 3)
    g, _ = np.polynomial.legendre.leggauss(r - 1)
    s = (g + 1) / 2                                                    # Gauss points in [0, 1]
    B = _local_basis(r)
    V = [np.stack([P.polyval(s, P.polyder(b, d) if d else b) for b in B], axis=1) for d in range(3)]
    h = np.diff(x)                                                     # (n - 1,)
    X = (x[:-1, None] + h[:, None] * s[None, :]).ravel()               # collocation points
    hh = np.repeat(h, r - 1)
    pX, qX, rX, fX = (np.array([fn(t) for t in X]) for fn in (prob.p, prob.q, prob.r, prob.f))
    sc = np.repeat(_scale(r, h), r - 1, axis=0)                        # (len(X), r + 1)
    Vt = [np.tile(V[d], (n - 1, 1)) / hh[:, None] ** d for d in range(3)]
    vals = (pX[:, None] * Vt[2] + qX[:, None] * Vt[1] + rX[:, None] * Vt[0]) * sc
    ii = np.repeat(np.arange(n - 1), r - 1)
    cols = np.concatenate([np.stack([2 * ii, 2 * ii + 1, 2 * ii + 2, 2 * ii + 3], axis=1),
                           2 * n + ii[:, None] * (r - 3) + np.arange(r - 3)[None, :]], axis=1)
    rows = np.repeat(np.arange(len(X)), r + 1)
    L = sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(len(X), N))
    C, d = _bc_rows(prob, n)
    C = sp.hstack([sp.csr_matrix(C), sp.csr_matrix((2, N - 2 * n))]).tocsr()
    K = sp.vstack([C, L]).tocsr()
    b = np.concatenate([d, fX])
    t1 = time.perf_counter()
    lu = spla.splu(K.tocsc(), permc_spec="COLAMD")
    z = lu.solve(b)
    z = z + lu.solve(b - K @ z)
    t2 = time.perf_counter()
    return OSCSolution(x, z, r, K.shape, K.nnz, lu.L.nnz + lu.U.nnz,
                       {"assembly": t1 - t0, "solve": t2 - t1})
