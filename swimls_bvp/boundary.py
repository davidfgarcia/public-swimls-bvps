"""Half-line boundary criterion for SWIMLS collocation (one end at a time).

Unit grid, nodes 0..J, scaled operator d^2 + lam (lam = r h^2 / p, q = 0).  The analysed
end is the RIGHT end (node J), with its boundary condition ("dirichlet": y_J = 0, or
"neumann": y'_J = 0, the h -> 0 limit of a Robin condition) and the closure under test.
The left end is made harmless: symmetric points (1/3, 2/3) in its first intervals and
no boundary condition.  The matrix is then (2J + 1) x (2J + 2): one free direction (the
smooth mode that the missing left condition leaves undetermined) is always in the null
space and does not appear among the 2J + 1 singular values.

  sigma_min(J) -> positive limit      : the end is stable;
  sigma_min(J) -> 0 geometrically     : a boundary mode (decaying into the interior)
                                        satisfies the end conditions -> unstable;
  sigma_min(lam) dips at some lam*    : resonance on the grid with -h^2 r/p = lam*.

`closure(k)` gives the collocation fractions of the interval at distance k from the right
end (k = 0 is the last interval).
"""
from __future__ import annotations

import numpy as np

from .bvp import BVP, collocation_points
from .supports import DEFAULT_WEIGHT, paper_c
from .swimls1d import SWIMLS1D

VARIANTS = {"hermite": ((0, 1), 2), "embedded": ((0, 1, 2), 4)}
SYM = (1 / 3, 2 / 3)


def half_line_matrix(mode, m, closure, J=40, lam=0.0, bc="dirichlet", c_delta=None,
                     left_sym=4, weight=None):
    weight = weight or DEFAULT_WEIGHT
    if c_delta is None:
        c_delta = paper_c(mode, m, weight)
    orders, alpha = VARIANTS[mode]
    nodes = np.arange(J + 1, dtype=float)
    op = SWIMLS1D(nodes, orders, m, alpha, c_delta, weight=weight)
    n = J + 1
    T = np.zeros((op.R, 2 * n))
    for i in range(n):
        T[op.index(i, 0), 2 * i] = 1.0
        T[op.index(i, 1), 2 * i + 1] = 1.0
        if mode == "embedded":                      # h^2 y'' = -lam y  (homogeneous)
            T[op.index(i, 2), 2 * i] = -lam

    def kind(i, N):
        return SYM if i < left_sym else closure(N - 1 - i)

    xs = collocation_points(nodes, kind=kind)
    rows = []
    for x in xs:
        p0, _, p2 = op.phi(x)
        rows.append((p2 + lam * p0) @ T)
    bcrow = np.zeros(2 * n)
    bcrow[2 * (n - 1) + (0 if bc == "dirichlet" else 1)] = 1.0
    return np.vstack([bcrow] + rows)


def sigma_min(mode, m, closure, J=40, lam=0.0, bc="dirichlet", c_delta=2.0, vectors=False):
    K = half_line_matrix(mode, m, closure, J, lam, bc, c_delta)
    U, S, Vt = np.linalg.svd(K)
    if not vectors:
        return S[-1]
    # right singular vector of the smallest singular value (the null direction is the
    # extra row of Vt beyond len(S)); its y-components by node
    v = Vt[len(S) - 1]
    return S[-1], np.abs(v[0::2])
