"""Strong-form (weighted-residual) Galerkin for the 2-D Poisson problem on the square, with
the trial space, rows and boundary treatment of the sparse collocation solver (sparse2d).

    sum_q w_q phi_t(x_q) (Delta u_h - f)(x_q) = 0      for every free unknown t,

where phi_t is the SWIMLS shape function of unknown t (u, d_x u or d_y u at a node), over
G x G Gauss points on each grid cell (aligned with the nodes).  No integration by parts, so
the exact solution satisfies the equations for any quadrature if it lies in the trial space
(as in 1-D, quadrature_bvps.galerkin "strong").  Tests of the hard-constrained unknowns
(boundary nodal u and tangential derivative) are dropped; the boundary rows u_h = g at Gauss
points on the edges (weight 1/h^2) are those of collocation.  The Galerkin rows are scaled by
1/h^2 (cell area) so that they are O(1) like collocation rows, and the whole system is solved
by least squares (sparse2d.lsq_solve).

`system="square"` (the classical Galerkin): Galerkin tests only, the boundary enforced through
the nodal constraints alone (no edge rows), so there are as many equations as free unknowns;
solved by sparse LU (SuperLU, COLAMD ordering; the matrix is not symmetric).  On the square
the nodal constraints do not fix the trace of u_h between boundary nodes (the SWIMLS
approximant there depends on interior data too), so this variant leaves it free.

Assembly: Phi (shape values) and L (Laplacian rows) at the quadrature points are sparse
matrices over the unknowns, and the Galerkin block is Phi^T W L - one sparse product.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from swimls_bvp.poisson2d import grid
from swimls_bvp.swimls2d import SWIMLS2D

from .rows2d import RowEval2D
from .sparse2d import GAUSS, SparseSolution, _Builder, _finish


class _GalerkinBuilder:
    """Galerkin rows (tests = free unknowns) stacked on top of a collocation builder's rows."""

    def __init__(self, B, Ag, bg):
        self.B, self.Ag, self.bg = B, Ag, bg
        self.col, self.const = B.col, B.const

    def matrix(self):
        A, b = self.B.matrix()
        return sp.vstack([self.Ag, A]).tocsr(), np.concatenate([self.bg, b])


def solve_square_strong(prob, n, mode="hermite", degree=4, alpha=None, c_delta=1.0,
                        cutoff=1e-20, method="cholmod", weight="gauss", adapt=None, G=4,
                        stats=None, system="lsq"):
    times = {}
    t, nodes = grid(n)
    h = t[1] - t[0]
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    ev = RowEval2D(op, stats, weight, adapt)
    B = _Builder(op, mode, np.array([prob.f(*p) for p in nodes]))
    fixed = {}
    for k, (x, y) in enumerate(nodes):
        on_x, on_y = x in (0.0, 1.0), y in (0.0, 1.0)
        if on_x or on_y:
            gu, gx, gy = prob.g(x, y)
            fixed[3 * k] = gu
            if on_y:
                fixed[3 * k + 1] = gx
            if on_x:
                fixed[3 * k + 2] = gy
    t0 = time.perf_counter()
    s, w = np.polynomial.legendre.leggauss(G)
    s, w = (s + 1) / 2, w / 2                                     # on [0, 1]
    n3 = 3 * len(nodes)
    pr, pc, pv, lr, lc, lv, kn, fq, wq = [], [], [], [], [], [], [], [], []
    q = 0
    for i in range(n - 1):
        for j in range(n - 1):
            for a, wa in zip(s, w):
                for b, wb in zip(s, w):
                    x, y = t[i] + a * h, t[j] + b * h
                    keep, R = ev.rows((x, y), ("u", "lap"))
                    cols = B.col[keep]
                    unk = cols >= 0
                    pr.append(np.full(unk.sum(), q)), pc.append(cols[unk])
                    pv.append(R["u"][unk])
                    lr.append(np.full(unk.sum(), q)), lc.append(cols[unk])
                    lv.append(R["lap"][unk])
                    kn.append(R["lap"][~unk] @ B.const[keep][~unk])  # known-data part of Lap u_h
                    fq.append(prob.f(x, y))
                    wq.append(wa * wb * h * h)
                    q += 1
    Phi = sp.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))),
                        shape=(q, n3))
    L = sp.csr_matrix((np.concatenate(lv), (np.concatenate(lr), np.concatenate(lc))),
                      shape=(q, n3))
    W = sp.diags(np.array(wq) / h ** 2)                            # rows scaled by 1/h^2
    Ag = (Phi.T @ W @ L).tocsr()
    bg = Phi.T @ (W @ (np.array(fq) - np.array(kn)))
    tests = np.setdiff1d(np.arange(n3), list(fixed))               # drop constrained tests
    Ag, bg = Ag[tests], bg[tests]
    times["galerkin"] = time.perf_counter() - t0
    if system == "square":
        z0 = np.zeros(n3)
        for i, v in fixed.items():
            z0[i] = v
        A = Ag[:, tests].tocsc()                                   # free unknowns = tests
        b = bg - Ag @ z0
        times["rows"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        lu = spla.splu(A, permc_spec="COLAMD")
        zf = lu.solve(b)
        zf = zf + lu.solve(b - A @ zf)                             # one refinement step
        times["solve"] = time.perf_counter() - t1
        z = z0.copy()
        z[tests] = zf
        data = np.zeros(op.R)
        data[B.col >= 0] = z[B.col[B.col >= 0]]
        data += B.const
        info = {"nnz_LU": lu.L.nnz + lu.U.nnz, "residual": float(np.linalg.norm(A @ zf - b)),
                "galerkin_rows": A.shape[0]}
        return SparseSolution(nodes, z, op, data, A.shape, A.nnz, times, info)
    wbd = 1.0 / h ** 2
    for i in range(n - 1):
        for a in GAUSS:
            for (x, y) in ((t[i] + a * h, 0.0), (t[i] + a * h, 1.0),
                           (0.0, t[i] + a * h), (1.0, t[i] + a * h)):
                keep, R = ev.rows((x, y), ("u",))
                B.add(keep, R["u"], prob.g(x, y)[0], wbd)
    times["rows"] = time.perf_counter() - t0
    sol = _finish(_GalerkinBuilder(B, Ag, bg), op, fixed, method, times, nodes)
    sol.info["galerkin_rows"] = Ag.shape[0]
    return sol


def solve_disk_strong(f, g, n, mode="embedded", degree=6, alpha=None, c_delta=2.25,
                      cutoff=1e-16, weight="bump-tensor", adapt=None, order=7, level=None,
                      level_offset=1):
    """Strong-form Galerkin on the unit disk, square system (the classical Galerkin).

    Trial space, rows and hard boundary constraints as `sparse2d.solve_disk(hard=True)`: at a
    boundary node u = g and the tangential derivative are fixed, (u_x, u_y) = g_t tau + s nu with
    the normal slope s free.  With the substitution z = z0 + Z w (free unknowns w), the residual
    Delta u_h - f is tested against the shape functions of w on a background quadrature over the
    curved isoparametric P3 mesh of the FEM baseline (`baselines2d.disk_quadrature`, rule of
    degree `order`; no cut cells).  Mesh level: `level`, or `level_offset` levels finer than the
    one whose mean edge is closest to h (default 1: mean edge h/1.4 to h/2).  The strong form is
    not exact for a solution outside the trial space, and a background mesh near h under-resolves
    the compact trial functions (E7b: 16x worse at n = 33).  Square system in w, sparse LU.  The rows are scaled by 1/h^2.
    """
    from scipy.sparse.linalg import splu
    from swimls_bvp.poisson2d import disk_nodes
    from .baselines2d import disk_quadrature
    times = {}
    t0 = time.perf_counter()
    nodes, isb, h = disk_nodes(n)
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    if adapt is not None and weight == "bump-tensor":
        adapt = dict(dict(box=(-1.0, 1.0)), **adapt)
    ev = RowEval2D(op, None, weight, adapt)
    B = _Builder(op, mode, np.array([f(*p) for p in nodes]))
    if level is None:                     # init_circle(r): mean edge ~ 0.3436 / 2^(r - 2)
        level = int(np.clip(round(np.log2(0.3436 / h)) + 2 + level_offset, 2, 9))
    X, Wq = disk_quadrature(level, order)
    n3 = 3 * len(nodes)
    pr, pc, pv, lv, kn = [], [], [], [], []
    for q, (x, y) in enumerate(X):
        keep, R = ev.rows((x, y), ("u", "lap"))
        cols = B.col[keep]
        unk = cols >= 0
        pr.append(np.full(unk.sum(), q)), pc.append(cols[unk])
        pv.append(R["u"][unk]), lv.append(R["lap"][unk])
        kn.append(R["lap"][~unk] @ B.const[keep][~unk])
    r_, c_ = np.concatenate(pr), np.concatenate(pc)
    Phi = sp.csr_matrix((np.concatenate(pv), (r_, c_)), shape=(len(X), n3))
    L = sp.csr_matrix((np.concatenate(lv), (r_, c_)), shape=(len(X), n3))
    # hard boundary constraints: z = z0 + Z w (as sparse2d._finish with slopes)
    z0 = np.zeros(n3)
    rows, cols, vals, ncol = [], [], [], 0
    removed = set()
    slopes = {}
    for k in np.nonzero(isb)[0]:
        x, y = nodes[k]
        gu, gx, gy = g(x, y)
        z0[3 * k] = gu
        tau, nu = np.array([-y, x]), np.array([x, y])
        z0[3 * k + 1: 3 * k + 3] = (tau @ (gx, gy)) * tau
        removed |= {3 * k, 3 * k + 1, 3 * k + 2}
        slopes[k] = nu
    for i in range(n3):
        if i not in removed:
            rows.append(i); cols.append(ncol); vals.append(1.0); ncol += 1
    for k, nu in slopes.items():
        rows += [3 * k + 1, 3 * k + 2]; cols += [ncol, ncol]; vals += [nu[0], nu[1]]
        ncol += 1
    Z = sp.csr_matrix((vals, (rows, cols)), shape=(n3, ncol))
    W = sp.diags(Wq / h ** 2)
    PZ = (Phi @ Z).tocsr()
    A = (PZ.T @ W @ (L @ Z)).tocsc()
    b = PZ.T @ (W @ (np.array([f(x, y) for x, y in X]) - np.array(kn) - L @ z0))
    times["rows"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    lu = splu(A, permc_spec="COLAMD")
    w = lu.solve(b)
    w = w + lu.solve(b - A @ w)
    times["solve"] = time.perf_counter() - t1
    z = z0 + Z @ w
    data = np.zeros(op.R)
    data[B.col >= 0] = z[B.col[B.col >= 0]]
    data += B.const
    info = {"nnz_LU": lu.L.nnz + lu.U.nnz, "quad_points": len(X), "level": level}
    sol = SparseSolution(nodes, z, op, data, A.shape, A.nnz, times, info)
    sol.is_boundary, sol.h = isb, h
    return sol
