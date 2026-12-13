"""SWIMLS collocation on a finite unit grid and its factorization A = B D.

Unit grid: nodes 0..N (h = 1), model operator y'' + lam y (constant coefficients), unknowns
u = (y_0, b_0, y_1, b_1, ..., y_N, b_N) with b_j = y'(x_j) (= h y' in grid units).  Rows:
two boundary rows, then two collocation rows per interval (interval i: points i + s_k).

At lam = 0 every collocation row annihilates the affine functions (polynomial reproduction,
also next to the ends), so it factors through the "Hermite differences" of the interval
    z_i = y_{i+1} - y_i - (b_i + b_{i+1}) / 2,     g_i = b_{i+1} - b_i,
which vanish exactly on affine functions.  With D the square matrix [boundary rows; (z, g)],
A = B D with B = [[I, 0], [0, B']].  B' is Toeplitz-like (interior rows: the infinite-grid
symbol B(theta) = S(theta) D(theta)^{-1}), and its rows are exponentially localized: a row
supported near the left end is the tail sum, from the right, of the corresponding row of A.
See the paper, Section 5.
"""
from __future__ import annotations

import numpy as np

from .bvp import collocation_points
from .supports import DEFAULT_WEIGHT, paper_c
from .swimls1d import SWIMLS1D

VARIANTS = {"hermite": ((0, 1), 2), "embedded": ((0, 1, 2), 4)}


def bc_row(N, end, kind):
    """Boundary row: end 'left'/'right', kind 'dirichlet' (y) or 'neumann' (y')."""
    r = np.zeros(2 * (N + 1))
    node = 0 if end == "left" else N
    r[2 * node + (0 if kind == "dirichlet" else 1)] = 1.0
    return r


def finite_matrix(mode, m, pts, N, lam=0.0, bc=("dirichlet", "dirichlet"), c_delta=None,
                  cutoff=1e-32, weight=None):
    """Square matrix A (2(N+1) x 2(N+1)) of SWIMLS collocation for y'' + lam y on 0..N.

    `pts` is a pair of fractions used in every interval, or a callable kind(i, N) as in
    bvp.collocation_points."""
    weight = weight or DEFAULT_WEIGHT
    if c_delta is None:
        c_delta = paper_c(mode, m, weight)
    orders, alpha = VARIANTS[mode]
    nodes = np.arange(N + 1, dtype=float)
    op = SWIMLS1D(nodes, orders, m, alpha, c_delta, cutoff, weight=weight)
    T = np.zeros((op.R, 2 * (N + 1)))
    for i in range(N + 1):
        T[op.index(i, 0), 2 * i] = 1.0
        T[op.index(i, 1), 2 * i + 1] = 1.0
        if mode == "embedded":                       # y'' = -lam y   (homogeneous ODE)
            T[op.index(i, 2), 2 * i] = -lam
    xs = collocation_points(nodes, kind=pts if callable(pts) else tuple(pts))
    rows = [bc_row(N, "left", bc[0]), bc_row(N, "right", bc[1])]
    for x in xs:
        p0, _, p2 = op.phi(x)
        rows.append((p2 + lam * p0) @ T)
    return np.array(rows)


def difference_matrix(N, bc=("dirichlet", "dirichlet")):
    """D = [boundary rows; z_0, g_0, z_1, g_1, ...]: square, 2(N+1) x 2(N+1)."""
    D = np.zeros((2 * (N + 1), 2 * (N + 1)))
    D[0] = bc_row(N, "left", bc[0])
    D[1] = bc_row(N, "right", bc[1])
    for i in range(N):
        z, g = D[2 + 2 * i], D[3 + 2 * i]
        z[2 * i], z[2 * i + 2] = -1.0, 1.0
        z[2 * i + 1], z[2 * i + 3] = -0.5, -0.5
        g[2 * i + 1], g[2 * i + 3] = -1.0, 1.0
    return D


def factor(A, N, bc=("dirichlet", "dirichlet")):
    """B with A = B D, computed by a linear solve with D^T.  (In exact terms each row of B is
    a set of tail sums of the corresponding row of A, which is why it is localized; see the
    note.)  Returns B and the residual |A - B D|_max as a check."""
    D = difference_matrix(N, bc)
    B = np.linalg.solve(D.T, A.T).T
    return B, np.max(np.abs(B @ D - A))


def symbol_D(theta):
    e = np.exp(1j * theta)
    return np.array([[e - 1.0, -(1.0 + e) / 2.0], [0.0, e - 1.0]])


def symbol_B(us, theta):
    """B(theta) = S(theta) D(theta)^{-1} on the infinite grid (lam = 0), with the limit at
    theta = 0 taken from a small symmetric pair of angles."""
    if abs(theta) < 1e-6:
        t = 1e-3
        return 0.5 * (symbol_B(us, t) + symbol_B(us, -t))
    return us.matrix(theta) @ np.linalg.inv(symbol_D(theta))


def winding_det_B(us, K=4096, tol=1e-3):
    """Winding number of det B(theta) about 0 over theta in [0, 2 pi), and min |det B|.

    The winding number is only meaningful when det B stays away from 0 on the sampling grid.
    If min |det B| < tol (det B vanishes, or nearly so, somewhere on the circle) the number
    is not reliable (it changes with K: in one observed case -1 for K = 512 with min 1e-3, -1 with
    min 7e-5 for K = 4096), so it is *flagged* by returning None instead of an integer."""
    th = np.linspace(0, 2 * np.pi, K, endpoint=False)
    d = np.array([np.linalg.det(symbol_B(us, t)) for t in th])
    mn = float(np.min(np.abs(d)))
    if mn < tol:
        return None, mn
    ang = np.unwrap(np.angle(np.r_[d, d[0]]))
    return int(np.round((ang[-1] - ang[0]) / (2 * np.pi))), mn
