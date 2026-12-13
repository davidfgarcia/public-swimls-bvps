"""Least-squares SWIMLS collocation for the Dirichlet problem  Delta u = f  on [0, 1]^2,
u = g on the boundary, on a uniform n x n grid of nodes.

Unknowns: u_i, (u_x)_i, (u_y)_i at every node (3 per node).  Variants:
  * "hermite"  - SWIMLS interpolant of {u, u_x, u_y}, alpha = 2;
  * "embedded" - SWIMLS interpolant of {u, u_x, u_y, Delta u} with Delta u_i = f(x_i) taken
                 from the PDE (alpha = 4: by the exactness rule the Laplacian datum is then
                 reproduced, Delta^2 |xi|^2 = 0), so the approximant satisfies the PDE
                 exactly at every node and adds no unknowns.
Equations:
  * Delta u_h = f at 2 x 2 Gauss points of every cell;
  * u_h = g at 2 Gauss points of every boundary edge segment, weighted by 1/h^2 to match
    the size of the Laplacian rows;
  * at boundary nodes u and the tangential derivative are fixed to g and its derivative
    (both at corners); they are eliminated.
The overdetermined system is solved by dense least squares (fine for the pilot sizes).

Also: the 5-point and compact 9-point finite-difference baselines on the same grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .swimls2d import SWIMLS2D

GAUSS = ((1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2)


@dataclass
class Poisson2D:
    f: Callable            # f(x, y)
    g: Callable            # g(x, y) -> (u, u_x, u_y): exact boundary data (and derivatives)
    lapf: Callable | None = None   # Delta f, for the compact 9-point scheme
    exact: Callable | None = None  # exact(x, y) -> (u, u_x, u_y)


def grid(n):
    t = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(t, t, indexing="ij")
    return t, np.c_[X.ravel(), Y.ravel()]          # node k = i * n + j  <->  (t_i, t_j)


@dataclass
class Solution2D:
    nodes: np.ndarray
    z: np.ndarray            # unknowns per node (u, ux, uy), length 3N
    op: SWIMLS2D
    data: np.ndarray
    rows: int
    cols: int

    @property
    def u(self):
        return self.z[0::3]

    def evaluate(self, P):
        return self.op.evaluate(P, self.data)


def solve_swimls_poisson(prob: Poisson2D, n, mode="hermite", degree=4, alpha=None,
                         c_delta=1.0, cutoff=1e-20):
    t, nodes = grid(n)
    h = t[1] - t[0]
    N = len(nodes)
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)

    # data = T z + c0
    T = np.zeros((op.R, 3 * N))
    c0 = np.zeros(op.R)
    for k in range(N):
        for q, s in enumerate(("u", "dx", "dy")):
            T[op.index(k, s), 3 * k + q] = 1.0
        if mode == "embedded":
            c0[op.index(k, "lap")] = prob.f(*nodes[k])

    # fixed unknowns at boundary nodes
    fixed = {}
    for k, (x, y) in enumerate(nodes):
        on_x = x in (0.0, 1.0)
        on_y = y in (0.0, 1.0)
        if on_x or on_y:
            gu, gx, gy = prob.g(x, y)
            fixed[3 * k] = gu
            if on_y:                      # horizontal edge: tangential derivative u_x
                fixed[3 * k + 1] = gx
            if on_x:                      # vertical edge: tangential derivative u_y
                fixed[3 * k + 2] = gy

    rows, rhs = [], []
    s = np.array(GAUSS)
    for i in range(n - 1):
        for j in range(n - 1):
            for a in s:
                for b in s:
                    x, y = t[i] + a * h, t[j] + b * h
                    _, _, H = op.phi((x, y))
                    lap = H[0] + H[2]
                    rows.append(lap @ T)
                    rhs.append(prob.f(x, y) - lap @ c0)
    wb = 1.0 / h ** 2
    for i in range(n - 1):
        for a in s:
            for (x, y) in ((t[i] + a * h, 0.0), (t[i] + a * h, 1.0),
                           (0.0, t[i] + a * h), (1.0, t[i] + a * h)):
                P0, _, _ = op.phi((x, y))
                rows.append(wb * (P0 @ T))
                rhs.append(wb * (prob.g(x, y)[0] - P0 @ c0))
    L = np.array(rows)
    r = np.array(rhs)
    fix_idx = np.array(sorted(fixed))
    fix_val = np.array([fixed[i] for i in fix_idx])
    free = np.setdiff1d(np.arange(3 * N), fix_idx)
    r = r - L[:, fix_idx] @ fix_val
    zf = np.linalg.lstsq(L[:, free], r, rcond=None)[0]
    z = np.zeros(3 * N)
    z[fix_idx] = fix_val
    z[free] = zf
    return Solution2D(nodes, z, op, T @ z + c0, L.shape[0], len(free))


def solve_fd_poisson(prob: Poisson2D, n, scheme="5pt"):
    """Nodal values of the 5-point or compact 9-point (O(h^4)) scheme."""
    t, nodes = grid(n)
    h = t[1] - t[0]
    m = n - 2
    U = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i in (0, n - 1) or j in (0, n - 1):
                U[i, j] = prob.g(t[i], t[j])[0]
    idx = lambda i, j: (i - 1) * m + (j - 1)
    A = np.zeros((m * m, m * m))
    b = np.zeros(m * m)
    if scheme == "5pt":
        st = {(0, 0): -4.0, (1, 0): 1.0, (-1, 0): 1.0, (0, 1): 1.0, (0, -1): 1.0}
        scale = 1.0 / h ** 2
    else:
        st = {(0, 0): -20.0, (1, 0): 4.0, (-1, 0): 4.0, (0, 1): 4.0, (0, -1): 4.0,
              (1, 1): 1.0, (1, -1): 1.0, (-1, 1): 1.0, (-1, -1): 1.0}
        scale = 1.0 / (6 * h ** 2)
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            row = idx(i, j)
            rhs = prob.f(t[i], t[j])
            if scheme != "5pt":
                rhs += h ** 2 / 12 * prob.lapf(t[i], t[j])
            for (di, dj), c in st.items():
                ii, jj = i + di, j + dj
                if 0 < ii < n - 1 and 0 < jj < n - 1:
                    A[row, idx(ii, jj)] += c * scale
                else:
                    rhs -= c * scale * U[ii, jj]
            b[row] = rhs
    U[1:-1, 1:-1] = np.linalg.solve(A, b).reshape(m, m)
    return nodes, U.ravel()


# --------------------------------------------------------------------------- #
# general domains: scattered nodes, boundary nodes with normals
# --------------------------------------------------------------------------- #
def disk_nodes(n, gap=0.3):
    """Nodes for the unit disk: Cartesian grid of spacing h = 2/(n-1) strictly inside,
    dropping points closer than gap*h to the circle, plus boundary nodes on the circle
    with spacing ~h.  Returns (nodes, is_boundary, h)."""
    t = np.linspace(-1.0, 1.0, n)
    h = t[1] - t[0]
    X, Y = np.meshgrid(t, t, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel()]
    r = np.hypot(P[:, 0], P[:, 1])
    inner = P[r < 1.0 - gap * h]
    nb = max(8, int(np.ceil(2 * np.pi / h)))
    th = 2 * np.pi * np.arange(nb) / nb
    bnd = np.c_[np.cos(th), np.sin(th)]
    nodes = np.vstack([inner, bnd])
    return nodes, np.r_[np.zeros(len(inner), bool), np.ones(nb, bool)], h


def solve_swimls_poisson_disk(f, g, n, mode="hermite", degree=4, alpha=None, c_delta=1.0,
                              cutoff=1e-20, oversample=2):
    """Least-squares SWIMLS collocation for Delta u = f on the unit disk, u = g on the circle.

    g(x, y) -> (u, u_x, u_y).  Rows:
      * Delta u_h = f on a cloud: the grid of spacing h/oversample (offset by h/(2 oversample))
        restricted to r < 1;
      * weighted by 1/h^2: u = g and the tangential derivative at boundary nodes, and
        u = g at the midpoints between boundary nodes.
    """
    nodes, isb, h = disk_nodes(n)
    N = len(nodes)
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    T = np.zeros((op.R, 3 * N))
    c0 = np.zeros(op.R)
    for k in range(N):
        for q, s in enumerate(("u", "dx", "dy")):
            T[op.index(k, s), 3 * k + q] = 1.0
        if mode == "embedded":
            c0[op.index(k, "lap")] = f(*nodes[k])
    rows, rhs = [], []
    hs = h / oversample
    t = np.arange(-1.0 + hs / 2, 1.0, hs)
    Xc, Yc = np.meshgrid(t, t, indexing="ij")
    C = np.c_[Xc.ravel(), Yc.ravel()]
    C = C[np.hypot(C[:, 0], C[:, 1]) < 1.0]
    for x, y in C:
        _, _, H = op.phi((x, y))
        lap = H[0] + H[2]
        rows.append(lap @ T)
        rhs.append(f(x, y) - lap @ c0)
    wb = 1.0 / h ** 2
    bidx = np.nonzero(isb)[0]
    for k in bidx:                                    # value and tangential derivative
        x, y = nodes[k]
        gu, gx, gy = g(x, y)
        e = np.zeros(3 * N)
        e[3 * k] = 1.0
        rows.append(wb * e)
        rhs.append(wb * gu)
        tx, ty = -y, x
        e = np.zeros(3 * N)
        e[3 * k + 1], e[3 * k + 2] = tx, ty
        rows.append(wb * h * e)                       # derivative rows scaled by h
        rhs.append(wb * h * (tx * gx + ty * gy))
    nb = len(bidx)
    for a in range(nb):                               # u = g between boundary nodes
        th = 2 * np.pi * (a + 0.5) / nb
        x, y = np.cos(th), np.sin(th)
        P0, _, _ = op.phi((x, y))
        rows.append(wb * (P0 @ T))
        rhs.append(wb * (g(x, y)[0] - P0 @ c0))
    L = np.array(rows)
    z = np.linalg.lstsq(L, np.array(rhs), rcond=None)[0]
    sol = Solution2D(nodes, z, op, T @ z + c0, L.shape[0], L.shape[1])
    sol.is_boundary = isb
    sol.h = h
    return sol


def solve_shortley_weller_disk(f, g, n):
    """Shortley-Weller 5-point scheme on the unit disk (O(h^2)); grid of spacing
    h = 2/(n-1) on [-1, 1]^2, unknowns at grid points with r < 1, boundary values taken
    where the grid lines cross the circle.  Returns (points, values)."""
    t = np.linspace(-1.0, 1.0, n)
    h = t[1] - t[0]
    inside = {(i, j): None for i in range(n) for j in range(n) if np.hypot(t[i], t[j]) < 1.0}
    keys = list(inside)
    for k, key in enumerate(keys):
        inside[key] = k
    A = np.zeros((len(keys), len(keys)))
    b = np.zeros(len(keys))
    for (i, j), k in inside.items():
        x, y = t[i], t[j]
        b[k] = f(x, y)
        for axis in (0, 1):
            arms = []
            for sgn in (1, -1):
                nb = (i + sgn, j) if axis == 0 else (i, j + sgn)
                if nb in inside:
                    arms.append((h, inside[nb], None))
                else:                                   # distance to the circle along the axis
                    if axis == 0:
                        xb = sgn * np.sqrt(1.0 - y * y)
                        d = abs(xb - x)
                        arms.append((d, None, g(xb, y)[0]))
                    else:
                        yb = sgn * np.sqrt(1.0 - x * x)
                        d = abs(yb - y)
                        arms.append((d, None, g(x, yb)[0]))
            (dp, kp, gp), (dm, km, gm) = arms
            cp, cm = 2.0 / (dp * (dp + dm)), 2.0 / (dm * (dp + dm))
            A[k, k] -= cp + cm
            for c, kk, gv in ((cp, kp, gp), (cm, km, gm)):
                if kk is None:
                    b[k] -= c * gv
                else:
                    A[k, kk] += c
    v = np.linalg.solve(A, b)
    pts = np.array([(t[i], t[j]) for (i, j) in keys])
    return pts, v
