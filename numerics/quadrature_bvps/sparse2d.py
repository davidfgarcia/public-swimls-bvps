"""Sparse least-squares SWIMLS collocation for Delta u = f in 2-D (square and disk).

Same discretisations as the dense solvers of `swimls_bvp/poisson2d.py` - same unknowns, rows, weights and constraints - so results can be checked against
them, but assembled row by row into a sparse matrix with the row-mode evaluator
(`rows2d.RowEval2D`, O(R M) per row) and solved by a sparse least-squares method.

Square (as `solve_swimls_poisson`): unknowns (u, u_x, u_y) per node; u and the tangential
derivative at boundary nodes are hard constraints (eliminated); rows Delta u_h = f at 2 x 2
Gauss points per cell; rows u_h = g at 2 Gauss points per boundary edge segment, weight 1/h^2.

Disk (as `solve_swimls_poisson_disk`): nodes from `disk_nodes`; rows Delta u_h = f on the
cloud of spacing h/2; boundary rows (value and h-scaled tangential derivative at boundary
nodes, value between them) weighted by 1/h^2, as least-squares rows.  `hard=True` makes the
nodal boundary conditions hard constraints instead, as on the square: u is fixed and the
slopes are written (u_x, u_y) = g_t tau + s nu with the normal derivative s the only unknown
(tau, nu unit tangent and normal); a variant of the dense solver.

Solvers for min ||A z - b||:
  "augmented" - the augmented system [[I, A], [A^T, 0]] (r, z) = (b, 0), sparse LU (SuperLU);
                does not square the condition number;
  "csne"      - corrected semi-normal equations: z = (A^T A)^-1 A^T b by sparse LU of A^T A,
                then iterative refinement z += (A^T A)^-1 A^T (b - A z) (converges when
                cond(A)^2 eps < 1, recovering least-squares accuracy);
  "cholmod"   - the same with a supernodal sparse Cholesky of A^T A (CHOLMOD, via
                scikit-sparse; needs SuiteSparse installed). Much less fill and time than
                SuperLU on A^T A; the default when available.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from swimls_bvp.poisson2d import GAUSS, disk_nodes, grid
from swimls_bvp.swimls2d import SWIMLS2D

from .rows2d import RowEval2D


def _evaluator(op, stats, weight, adapt, engine):
    """engine: "python" (rows2d.RowEval2D, row by row) or "numba" (rows2d_numba, batched)."""
    if engine == "python":
        return RowEval2D(op, stats, weight, adapt)
    if engine == "numba":
        from .rows2d_numba import RowEval2DNumba
        return RowEval2DNumba(op, stats, weight, adapt)
    raise ValueError("engine must be 'python' or 'numba'")


@dataclass
class SparseSolution:
    nodes: np.ndarray
    z: np.ndarray                 # (u, u_x, u_y) per node
    op: SWIMLS2D
    data: np.ndarray
    shape: tuple
    nnz: int
    times: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def u(self):
        return self.z[0::3]


class _Builder:
    """Collects sparse rows over the 3N unknowns; data -> unknown map of the operator."""

    def __init__(self, op, mode, fvals):
        self.op, self.N = op, len(op.nodes)
        K = len(op.symbols)
        sym = np.array(op.symbols)[op.row_sym]
        self.col = np.where(sym == "u", 3 * op.row_node,
                   np.where(sym == "dx", 3 * op.row_node + 1,
                   np.where(sym == "dy", 3 * op.row_node + 2, -1)))
        self.const = np.zeros(op.R)                       # data not carried by unknowns
        if mode == "embedded":
            lap = sym == "lap"
            self.const[lap] = fvals[op.row_node[lap]]
        self.r, self.c, self.v, self.rhs = [], [], [], []

    def add(self, keep, row, rhs, weight=1.0):
        i = len(self.rhs)
        cols = self.col[keep]
        unk = cols >= 0
        self.r.append(np.full(unk.sum(), i))
        self.c.append(cols[unk])
        self.v.append(weight * row[unk])
        self.rhs.append(weight * (rhs - row[~unk] @ self.const[keep][~unk]))

    def add_batch(self, ptr, keep, vals, rhs, weight=1.0):
        """Many rows at once (CSR block from `RowEval2DNumba.batch`); same as calling `add`
        for each row."""
        n = len(ptr) - 1
        i0 = len(self.rhs)
        rid = np.repeat(np.arange(n), np.diff(ptr))
        cols = self.col[keep]
        unk = cols >= 0
        corr = np.bincount(rid[~unk], vals[~unk] * self.const[keep][~unk], minlength=n)
        self.r.append(i0 + rid[unk])
        self.c.append(cols[unk])
        self.v.append(weight * vals[unk])
        self.rhs.extend((weight * (np.asarray(rhs, dtype=float) - corr)).tolist())

    def add_unit(self, cols, coefs, rhs, weight=1.0):
        i = len(self.rhs)
        self.r.append(np.full(len(cols), i))
        self.c.append(np.asarray(cols))
        self.v.append(weight * np.asarray(coefs, dtype=float))
        self.rhs.append(weight * rhs)

    def matrix(self):
        r, c, v = (np.concatenate(a) for a in (self.r, self.c, self.v))
        return sp.csr_matrix((v, (r, c)), shape=(len(self.rhs), 3 * self.N)), np.array(self.rhs)


def lsq_solve(A, b, method="augmented", refine=3):
    """Sparse least squares; returns (z, info)."""
    m, n = A.shape
    info = {}
    if method == "augmented":
        K = sp.bmat([[sp.identity(m, format="csc"), A], [A.T, None]], format="csc")
        lu = spla.splu(K, permc_spec="COLAMD")
        sol = lu.solve(np.concatenate([b, np.zeros(n)]))
        z = sol[m:]
        info["nnz_LU"] = lu.L.nnz + lu.U.nnz
        for _ in range(refine):                          # refinement on the augmented system
            res = np.concatenate([b, np.zeros(n)]) - K @ sol
            sol = sol + lu.solve(res)
        z = sol[m:]
    elif method == "cholmod":
        # corrected semi-normal equations with a supernodal Cholesky of A^T A (CHOLMOD,
        # fill-reducing ordering); needs scikit-sparse (and SuiteSparse)
        from sksparse.cholmod import cho_factor           # scikit-sparse >= 0.5
        F = cho_factor((A.T @ A).tocsc(), lower=True, order="best")
        z = F.solve(A.T @ b)
        nnz = F.nnz
        info["nnz_LU"] = int(nnz() if callable(nnz) else nnz)
        for _ in range(refine):
            z = z + F.solve(A.T @ (b - A @ z))
    elif method == "csne":
        AtA = (A.T @ A).tocsc()
        lu = spla.splu(AtA, permc_spec="MMD_AT_PLUS_A")
        z = lu.solve(A.T @ b)
        info["nnz_LU"] = lu.L.nnz + lu.U.nnz
        for _ in range(refine):
            z = z + lu.solve(A.T @ (b - A @ z))
    else:
        raise ValueError(method)
    info["residual"] = float(np.linalg.norm(A @ z - b))
    info["normal_residual"] = float(np.linalg.norm(A.T @ (b - A @ z)))
    return z, info


def _finish(B, op, fixed, method, times, nodes, slopes=None):
    """Eliminate the hard constraints and solve.  fixed: {unknown: value};
    slopes: {node k: (nu, offset)} replaces (u_x, u_y)_k by offset + s_k * nu (one unknown)."""
    t0 = time.perf_counter()
    A, b = B.matrix()
    n3 = A.shape[1]
    z0 = np.zeros(n3)
    for i, v in fixed.items():
        z0[i] = v
    slopes = slopes or {}
    rows, cols, vals = [], [], []
    ncol = 0
    removed = set(fixed)
    for k, (nu, off) in slopes.items():
        removed |= {3 * k + 1, 3 * k + 2}
    for i in range(n3):
        if i not in removed:
            rows.append(i); cols.append(ncol); vals.append(1.0); ncol += 1
    for k, (nu, off) in slopes.items():
        z0[3 * k + 1: 3 * k + 3] += off
        rows += [3 * k + 1, 3 * k + 2]; cols += [ncol, ncol]; vals += [nu[0], nu[1]]
        ncol += 1
    Z = sp.csr_matrix((vals, (rows, cols)), shape=(n3, ncol))
    b = b - A @ z0
    Af = (A @ Z).tocsr()
    times["matrix"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    w, info = lsq_solve(Af, b, method)
    times["solve"] = time.perf_counter() - t0
    z = z0 + Z @ w
    data = np.zeros(op.R)
    cols_ = B.col
    data[cols_ >= 0] = z[cols_[cols_ >= 0]]
    data += B.const
    return SparseSolution(nodes, z, op, data, Af.shape, Af.nnz, times, info)


def solve_square(prob, n, mode="hermite", degree=4, alpha=None, c_delta=1.0, cutoff=1e-20,
                 method="augmented", stats=None, weight="gauss",
                 adapt=None, engine="python"):
    times = {}
    t, nodes = grid(n)
    h = t[1] - t[0]
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    ev = _evaluator(op, stats, weight, adapt, engine)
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
    s = np.array(GAUSS)
    if engine == "numba":
        cells = (t[:-1, None] + s[None, :] * h).ravel()            # same order as the loops
        PX, PY = np.meshgrid(cells, cells, indexing="ij")
        PX = PX.reshape(n - 1, len(s), n - 1, len(s)).transpose(0, 2, 1, 3).ravel()
        PY = PY.reshape(n - 1, len(s), n - 1, len(s)).transpose(0, 2, 1, 3).ravel()
        ptr, keep, R = ev.batch(np.c_[PX, PY], ("lap",))
        B.add_batch(ptr, keep, R["lap"], np.array([prob.f(x, y) for x, y in zip(PX, PY)]))
        bp = []
        for i in range(n - 1):
            for a in s:
                bp += [(t[i] + a * h, 0.0), (t[i] + a * h, 1.0), (0.0, t[i] + a * h),
                       (1.0, t[i] + a * h)]
        bp = np.array(bp)
        ptr, keep, R = ev.batch(bp, ("u",))
        B.add_batch(ptr, keep, R["u"], np.array([prob.g(x, y)[0] for x, y in bp]), 1.0 / h ** 2)
        times["rows"] = time.perf_counter() - t0
        return _finish(B, op, fixed, method, times, nodes)
    for i in range(n - 1):
        for j in range(n - 1):
            for a in s:
                for bb in s:
                    x, y = t[i] + a * h, t[j] + bb * h
                    keep, R = ev.rows((x, y), ("lap",))
                    B.add(keep, R["lap"], prob.f(x, y))
    wb = 1.0 / h ** 2
    for i in range(n - 1):
        for a in s:
            for (x, y) in ((t[i] + a * h, 0.0), (t[i] + a * h, 1.0),
                           (0.0, t[i] + a * h), (1.0, t[i] + a * h)):
                keep, R = ev.rows((x, y), ("u",))
                B.add(keep, R["u"], prob.g(x, y)[0], wb)
    times["rows"] = time.perf_counter() - t0
    return _finish(B, op, fixed, method, times, nodes)


def solve_disk(f, g, n, mode="hermite", degree=4, alpha=None, c_delta=1.0, cutoff=1e-20,
               oversample=2, method="augmented", hard=False, stats=None, weight="gauss",
               adapt=None, engine="python"):
    times = {}
    nodes, isb, h = disk_nodes(n)
    syms = ("u", "dx", "dy") if mode == "hermite" else ("u", "dx", "dy", "lap")
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS2D(nodes, syms, degree, alpha, c_delta * h, cutoff)
    ev = _evaluator(op, stats, weight, adapt, engine)
    B = _Builder(op, mode, np.array([f(*p) for p in nodes]))
    t0 = time.perf_counter()
    hs = h / oversample
    tt = np.arange(-1.0 + hs / 2, 1.0, hs)
    Xc, Yc = np.meshgrid(tt, tt, indexing="ij")
    C = np.c_[Xc.ravel(), Yc.ravel()]
    C = C[np.hypot(C[:, 0], C[:, 1]) < 1.0]
    if engine == "numba":
        ptr, keep, R = ev.batch(C, ("lap",))
        B.add_batch(ptr, keep, R["lap"], f(C[:, 0], C[:, 1]))
    else:
        for x, y in C:
            keep, R = ev.rows((x, y), ("lap",))
            B.add(keep, R["lap"], f(x, y))
    wb = 1.0 / h ** 2
    bidx = np.nonzero(isb)[0]
    fixed, slopes = {}, {}
    for k in bidx:
        x, y = nodes[k]
        gu, gx, gy = g(x, y)
        if hard:                       # u and the tangential derivative exact (eliminated)
            fixed[3 * k] = gu
            tau, nu = np.array([-y, x]), np.array([x, y])          # unit circle
            slopes[k] = (nu, (tau @ (gx, gy)) * tau)
        else:
            B.add_unit([3 * k], [1.0], gu, wb)
            B.add_unit([3 * k + 1, 3 * k + 2], [-y, x], (-y) * gx + x * gy, wb * h)
    nb = len(bidx)
    if engine == "numba":
        th = 2 * np.pi * (np.arange(nb) + 0.5) / nb
        bp = np.c_[np.cos(th), np.sin(th)]
        ptr, keep, R = ev.batch(bp, ("u",))
        B.add_batch(ptr, keep, R["u"], g(bp[:, 0], bp[:, 1])[0], wb)
    else:
        for a in range(nb):
            th = 2 * np.pi * (a + 0.5) / nb
            x, y = np.cos(th), np.sin(th)
            keep, R = ev.rows((x, y), ("u",))
            B.add(keep, R["u"], g(x, y)[0], wb)
    times["rows"] = time.perf_counter() - t0
    sol = _finish(B, op, fixed, method, times, nodes, slopes)
    sol.is_boundary, sol.h = isb, h
    sol.evaluator = ev
    return sol
