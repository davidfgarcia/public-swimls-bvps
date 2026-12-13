"""Sparse SWIMLS collocation on the unit square for a Delta u + b u = f with Dirichlet or Robin
boundary conditions (for E11: the embedded variant against Hermite beyond Poisson-Dirichlet).

Same unknowns, rows, weights and solver as quadrature_bvps.sparse2d.solve_square, which is the
case a = 1, b = 0, Dirichlet (and is reproduced, tests/test_general2d.py):
- unknowns (u, u_x, u_y) per node; Hermite data {u, u_x, u_y}, embedded data {u, u_x, u_y, Delta u}
  with the nodal Laplacian from the PDE, Delta u_i = (f_i - b u_i) / a (a constant data row when
  b = 0, otherwise tied to the unknown u_i);
- rows a Delta u_h + b u_h = f at 2 x 2 Gauss points per cell;
- Dirichlet: u and the tangential derivative at boundary nodes are hard constraints; rows u_h = g at
  2 Gauss points per boundary edge segment, weight 1/h^2;
- Robin, d_n u + beta u = g (outward normal): least-squares rows at the boundary nodes (on the
  unknowns; two at corners, one per side) and at 2 Gauss points per boundary edge segment, all with
  weight 1/h (the rows carry one derivative); no hard constraints.
Problem: an object with a, b (numbers), f(x, y), exact(x, y) -> (u, u_x, u_y), bc = "dirichlet" or
("robin", beta).
"""
from __future__ import annotations

import time

import numpy as np

from swimls_bvp.poisson2d import GAUSS, grid
from swimls_bvp.swimls2d import SWIMLS2D

from .rows2d import RowEval2D
from .sparse2d import _Builder, _finish


class _GBuilder(_Builder):
    """_Builder with the embedded Laplacian data row tied to u_i when b != 0."""

    def __init__(self, op, mode, fvals, a, b):
        super().__init__(op, mode, fvals / a)
        sym = np.array(op.symbols)[op.row_sym]
        self.lap = (sym == "lap") if mode == "embedded" else np.zeros(op.R, bool)
        self.lap_col = 3 * op.row_node                    # u_i of the node of each data row
        self.lap_coef = -b / a

    def add(self, keep, row, rhs, weight=1.0):
        super().add(keep, row, rhs, weight)
        if self.lap_coef != 0.0:
            lp = self.lap[keep]
            if lp.any():
                i = len(self.rhs) - 1
                self.r.append(np.full(lp.sum(), i))
                self.c.append(self.lap_col[keep][lp])
                self.v.append(weight * self.lap_coef * row[lp])


def _sides(x, y):
    """Outward normals of the sides a boundary point lies on."""
    out = []
    if x == 0.0:
        out.append((-1.0, 0.0))
    if x == 1.0:
        out.append((1.0, 0.0))
    if y == 0.0:
        out.append((0.0, -1.0))
    if y == 1.0:
        out.append((0.0, 1.0))
    return out


def solve_square_general(prob, n, mode="hermite", degree=4, alpha=None, c_delta=1.0,
                         cutoff=1e-16, method="cholmod", weight="bump-tensor", adapt=None):
    times = {}
    t, nodes = grid(n)
    h = t[1] - t[0]
    a, b = float(prob.a), float(prob.b)
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    ev = RowEval2D(op, None, weight, adapt)
    B = _GBuilder(op, mode, np.array([prob.f(*p) for p in nodes]), a, b)
    robin = prob.bc != "dirichlet"
    beta = prob.bc[1] if robin else None

    def g_robin(x, y, nrm):
        u, ux, uy = prob.exact(x, y)
        return nrm[0] * ux + nrm[1] * uy + beta * u

    fixed = {}
    t0 = time.perf_counter()
    for k, (x, y) in enumerate(nodes):
        sides = _sides(x, y)
        if not sides:
            continue
        if robin:
            for nrm in sides:
                B.add_unit([3 * k, 3 * k + 1, 3 * k + 2], [beta, nrm[0], nrm[1]],
                           g_robin(x, y, nrm), 1.0 / h)
        else:
            gu, gx, gy = prob.exact(x, y)
            fixed[3 * k] = gu
            if y in (0.0, 1.0):
                fixed[3 * k + 1] = gx
            if x in (0.0, 1.0):
                fixed[3 * k + 2] = gy
    s = np.array(GAUSS)
    want = ("lap", "u") if b != 0.0 else ("lap",)
    for i in range(n - 1):
        for j in range(n - 1):
            for ga in s:
                for gb in s:
                    x, y = t[i] + ga * h, t[j] + gb * h
                    keep, R = ev.rows((x, y), want)
                    row = a * R["lap"] + (b * R["u"] if b != 0.0 else 0.0)
                    B.add(keep, row, prob.f(x, y))
    for i in range(n - 1):
        for ga in s:
            for (x, y) in ((t[i] + ga * h, 0.0), (t[i] + ga * h, 1.0),
                           (0.0, t[i] + ga * h), (1.0, t[i] + ga * h)):
                if robin:
                    (nrm,) = _sides(x, y)
                    keep, R = ev.rows((x, y), ("u", "dx", "dy"))
                    row = beta * R["u"] + nrm[0] * R["dx"] + nrm[1] * R["dy"]
                    B.add(keep, row, g_robin(x, y, nrm), 1.0 / h)
                else:
                    keep, R = ev.rows((x, y), ("u",))
                    B.add(keep, R["u"], prob.exact(x, y)[0], 1.0 / h ** 2)
    times["rows"] = time.perf_counter() - t0
    return _finish(B, op, fixed, method, times, nodes)
