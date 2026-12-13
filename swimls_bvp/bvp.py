"""Collocation solvers for the linear two-point BVP

    p(x) y'' + q(x) y' + r(x) y = f(x),   x in [a, b],
    a1 y(a) + b1 y'(a) = g1,              a2 y(b) + b2 y'(b) = g2.

Unknowns: the nodal values y_i and slopes y'_i (2n unknowns).

  * "hermite"  - SWIMLS Hermite interpolant of the data {y_i, y'_i}.
  * "embedded" - SWIMLS Hermite interpolant of {y_i, y'_i, y''_i} with the second
                 derivative *defined by the ODE*: y''_i = (f_i - q_i y'_i - r_i y_i) / p_i.
                 With alpha >= 4 the approximant reproduces y''_i, so it satisfies the
                 ODE exactly at every node.
  * osc_hermite_cubic - classical orthogonal spline collocation with C^1 cubic Hermite
                 elements (de Boor-Swartz), the baseline.

In all three the ODE is collocated at `per_interval` points per interval (Gauss-Legendre
points by default) and the boundary conditions are exact equations on (y_1, y'_1) and
(y_n, y'_n).  With per_interval = 2 the system is square (2n x 2n); with more points it
is solved by least squares with the two boundary rows as hard constraints.

precision="mp40" assembles the SWIMLS shape functions in 40-digit arithmetic (the
global solve stays in float64): float64 phi'' carries a relative error ~5e-14, which the
h^-2 size of the collocation rows turns into an error floor ~5e-14 h^-2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .supports import DEFAULT_WEIGHT, paper_c
from .swimls1d import SWIMLS1D


@dataclass
class BVP:
    p: Callable
    q: Callable
    r: Callable
    f: Callable
    a: float
    b: float
    bc_a: tuple          # (a1, b1, g1)
    bc_b: tuple          # (a2, b2, g2)
    exact: Callable | None = None      # exact(x) -> (y, y', y'') if known


def collocation_points(nodes, per_interval=2, kind="gauss"):
    """Collocation points.  `kind` is "gauss", "equi", a fixed tuple of fractions in (0, 1)
    used in every interval, or a callable kind(i, N) -> fractions for interval i of N
    (per-interval point sets, e.g. a different closure in the end intervals; the number of
    points may vary, and more than 2N - 2 points in total means least squares)."""
    if callable(kind):
        N = len(nodes) - 1
        out = []
        for i in range(N):
            s = np.asarray(kind(i, N), dtype=float)
            out.append(nodes[i] + (nodes[i + 1] - nodes[i]) * s)
        return np.concatenate(out)
    if isinstance(kind, (tuple, list, np.ndarray)):   # explicit fractions in (0, 1)
        s = np.asarray(kind, dtype=float)
    elif kind == "gauss":
        s, _ = np.polynomial.legendre.leggauss(per_interval)
        s = (s + 1) / 2
    else:  # equispaced interior points
        s = np.arange(1, per_interval + 1) / (per_interval + 1)
    left, right = nodes[:-1], nodes[1:]
    return (left[:, None] + (right - left)[:, None] * s[None, :]).ravel()


def _bc_rows(prob, n):
    a1, b1, g1 = prob.bc_a
    a2, b2, g2 = prob.bc_b
    C = np.zeros((2, 2 * n))
    C[0, 0], C[0, 1] = a1, b1
    C[1, 2 * n - 2], C[1, 2 * n - 1] = a2, b2
    return C, np.array([g1, g2], dtype=float)


def _solve(L, rhs, C, d):
    """Square system if sizes match, else LS on L z = rhs subject to C z = d."""
    if L.shape[0] + C.shape[0] == L.shape[1]:
        return np.linalg.solve(np.vstack([C, L]), np.concatenate([d, rhs]))
    # null-space method for the equality constraints
    z0 = np.linalg.lstsq(C, d, rcond=None)[0]
    _, _, Vt = np.linalg.svd(C)
    N = Vt[C.shape[0]:].T
    w = np.linalg.lstsq(L @ N, rhs - L @ z0, rcond=None)[0]
    return z0 + N @ w


@dataclass
class Solution:
    nodes: np.ndarray
    z: np.ndarray                    # [y_1, y'_1, y_2, y'_2, ...]
    evaluate: Callable               # X -> (u, u', u'')
    cond: float

    @property
    def y(self):
        return self.z[0::2]

    @property
    def dy(self):
        return self.z[1::2]


def moment_correct(op, x, phs, deg):
    """Restore the exact moment conditions of the rows (phi, phi', phi'') at x: row r must map
    the data of (t - x)^d to r! [d == r] for d <= deg.  These hold in exact arithmetic
    (polynomial reproduction) but rounding breaks them at the level eps * sum|phi^(r)|,
    which for phi'' is eps h^-2 and is not cancelled when the row is applied to a smooth
    function.  Minimum-norm correction on the rows of the 2(deg + 1) nearest nodes."""
    nd, rr = op.row_node, op.row_order
    t = op.nodes[nd] - x
    near = np.argsort(np.abs(op.nodes - x))[: 2 * (deg + 1)]
    sel = np.isin(nd, near)
    M = np.zeros((deg + 1, op.R))
    for d in range(deg + 1):
        ff = np.array([np.prod(np.arange(d - q + 1, d + 1)) if q <= d else 0.0 for q in rr])
        M[d] = ff * np.where(rr <= d, (t / op.delta) ** np.maximum(d - rr, 0), 0.0) \
            * op.delta ** (-rr.astype(float))              # data of ((t - x)/delta)^d
    Ms = M[:, sel]
    G = Ms @ Ms.T
    out = []
    for r, ph in enumerate(phs):
        tgt = np.zeros(deg + 1)
        if r <= deg:
            tgt[r] = np.prod(np.arange(1, r + 1)) / op.delta ** r
        defect = M @ ph - tgt
        ph = ph.copy()
        ph[sel] -= Ms.T @ np.linalg.solve(G, defect)
        out.append(ph)
    return tuple(out)


def solve_swimls(prob: BVP, nodes, mode="embedded", degree=4, alpha=4, c_delta=None,
                 per_interval=2, kind="gauss", cutoff=1e-32,
                 precision="float64", moments=None, differences=False, weight=None):
    """c_delta=None and weight=None select the paper's defaults (bump weight, supports.paper_c)."""
    weight = weight or DEFAULT_WEIGHT
    if c_delta is None:
        c_delta = paper_c(mode, degree, weight)
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    h = np.max(np.diff(nodes))
    orders = (0, 1, 2) if mode == "embedded" else (0, 1)
    op = SWIMLS1D(nodes, orders, degree, alpha, c_delta * h, cutoff, weight=weight)

    # data = T z + g
    T = np.zeros((op.R, 2 * n))
    g = np.zeros(op.R)
    for i, xi in enumerate(nodes):
        T[op.index(i, 0), 2 * i] = 1.0
        T[op.index(i, 1), 2 * i + 1] = 1.0
        if mode == "embedded":
            pi = prob.p(xi)
            T[op.index(i, 2), 2 * i] = -prob.r(xi) / pi
            T[op.index(i, 2), 2 * i + 1] = -prob.q(xi) / pi
            g[op.index(i, 2)] = prob.f(xi) / pi

    xs = collocation_points(nodes, per_interval, kind)
    Lphi = np.empty((len(xs), op.R))
    if precision == "float64":
        phi = op.phi
    else:   # e.g. "mp40": shape functions in 40-digit arithmetic, global solve in float64
        from .mpref import phi_mp
        phi = lambda x: phi_mp(op, x, dps=int(precision[2:]))
    for k, x in enumerate(xs):
        ph0, ph1, ph2 = phi(x)
        if moments is not None:     # restore exact polynomial reproduction
            ph0, ph1, ph2 = moment_correct(op, x, (ph0, ph1, ph2), moments)
        Lphi[k] = prob.p(x) * ph2 + prob.q(x) * ph1 + prob.r(x) * ph0
    L = Lphi @ T
    rhs = np.array([prob.f(x) for x in xs]) - Lphi @ g
    C, d = _bc_rows(prob, n)
    if differences:
        # Unknowns (y_0, w_1..w_{n-1}, b_0..b_{n-1}) with y_j = y_0 + sum_{k<=j} w_k.  The
        # y_0 column of a collocation row is its row sum over the y_j, which is known
        # exactly: L applied to the data of the constant 1 is r(xi) for the Hermite variant
        # (polynomial reproduction), plus the O(1) contribution of the ODE-defined slot for
        # the embedded variant.  The h^-2-sized entries then multiply the small differences
        # w_k ~ h y', so their rounding costs eps h^-1 instead of eps h^-2.
        sel0 = op.row_order == 0
        exact_sum = np.array([prob.r(x) for x in xs])
        if mode == "embedded":
            sel2 = op.row_order == 2
            exact_sum = exact_sum + Lphi[:, sel2] @ T[sel2][:, 0::2].sum(axis=1)
        Ky = np.vstack([C, L])[:, 0::2]
        Kb = np.vstack([C, L])[:, 1::2]
        tails = np.cumsum(Ky[:, ::-1], axis=1)[:, ::-1]        # sum_{j>=k} Ky[:, j]
        col0 = tails[:, 0].copy()
        col0[2:] = exact_sum
        Kd = np.hstack([col0[:, None], tails[:, 1:], Kb])
        zd = np.linalg.solve(Kd, np.concatenate([d, rhs]))
        yv = zd[0] + np.concatenate([[0.0], np.cumsum(zd[1:n])])
        z = np.empty(2 * n)
        z[0::2], z[1::2] = yv, zd[n:]
    else:
        z = _solve(L, rhs, C, d)
    data = T @ z + g
    K = np.vstack([C, L])
    cond = np.linalg.cond(K) if K.shape[0] == K.shape[1] else np.nan

    def evaluate(X):
        return op.evaluate(X, data)

    sol = Solution(nodes, z, evaluate, cond)
    sol.op, sol.data, sol.matrix = op, data, K
    sol.rhs = np.concatenate([d, rhs])
    return sol


# --------------------------------------------------------------------------- #
# baseline: C^1 cubic Hermite orthogonal spline collocation
# --------------------------------------------------------------------------- #
def _hermite_cubic(s, hk):
    """Basis values and derivatives (w.r.t. x) on an interval of length hk, s in [0, 1]."""
    H = np.array([1 - 3 * s**2 + 2 * s**3, hk * (s - 2 * s**2 + s**3),
                  3 * s**2 - 2 * s**3, hk * (-s**2 + s**3)])
    H1 = np.array([-6 * s + 6 * s**2, hk * (1 - 4 * s + 3 * s**2),
                   6 * s - 6 * s**2, hk * (-2 * s + 3 * s**2)]) / hk
    H2 = np.array([-6 + 12 * s, hk * (-4 + 6 * s), 6 - 12 * s, hk * (-2 + 6 * s)]) / hk**2
    return H, H1, H2


def solve_osc(prob: BVP, nodes, per_interval=2, kind="gauss"):
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    xs = collocation_points(nodes, per_interval, kind)
    L = np.zeros((len(xs), 2 * n))
    rhs = np.zeros(len(xs))
    for k, x in enumerate(xs):
        i = min(np.searchsorted(nodes, x) - 1, n - 2)
        hk = nodes[i + 1] - nodes[i]
        H, H1, H2 = _hermite_cubic((x - nodes[i]) / hk, hk)
        cols = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        L[k, cols] = prob.p(x) * H2 + prob.q(x) * H1 + prob.r(x) * H
        rhs[k] = prob.f(x)
    C, d = _bc_rows(prob, n)
    z = _solve(L, rhs, C, d)
    K = np.vstack([C, L])
    cond = np.linalg.cond(K) if K.shape[0] == K.shape[1] else np.nan

    def evaluate(X):
        X = np.atleast_1d(np.asarray(X, dtype=float))
        out = np.zeros((3, len(X)))
        for k, x in enumerate(X):
            i = int(np.clip(np.searchsorted(nodes, x) - 1, 0, n - 2))
            hk = nodes[i + 1] - nodes[i]
            c = z[2 * i: 2 * i + 4]
            for j, B in enumerate(_hermite_cubic((x - nodes[i]) / hk, hk)):
                out[j, k] = B @ c
        return out[0], out[1], out[2]

    return Solution(nodes, z, evaluate, cond)
