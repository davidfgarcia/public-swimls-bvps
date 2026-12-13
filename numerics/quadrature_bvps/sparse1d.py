"""Sparse 1-D SWIMLS collocation and strong-form Galerkin with compactly supported weights.

The 1-D evaluator (`hbmls.SWIMLS1D`, re-exported by `swimls_bvp`) forms its local fit only on
the rows inside the support, but it computes the weights of every node and returns full-length
vectors, so each call is O(N) and a solve O(N^2) in the evaluator alone.  `Local1D` evaluates the same formulas on the window of nodes inside the support
(found by bisection on the sorted nodes) and returns sparse rows; with a bump weight a solve is
then O(N) in the evaluator and banded in the linear algebra.

Boundary rule (as in 2-D, quadrature_bvps.rows2d): with `adapt`, a point whose local fit has
fewer than rows x (m + 1) rows, is rank deficient, or has cond G > cond, gets its support
radius enlarged by `grow` until it passes (at most `max` x delta).  Each point keeps its own
support for all its rows; the basis scale stays delta, so the rows remain exact on P_m.

Solvers (same systems as swimls_bvp.bvp.solve_swimls and quadrature_bvps.galerkin "strong",
assembled sparse and solved with SuperLU):
- `solve_collocation`: Hermite {y, y'} or embedded {y, y', y''} data with y'' from the ODE,
  `per_interval` Gauss points per interval, the two boundary rows; square system.
- `solve_strong`: the residual tested against the shape functions of the unknowns (y_i, y'_i;
  for the embedded trial space psi_t = sum_j T_jt phi_j) on G Gauss points per node interval;
  two tests replaced by the boundary rows as in galerkin.py; square system.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from swimls_bvp.bvp import _bc_rows, collocation_points
from swimls_bvp.swimls1d import SWIMLS1D
from hbmls.swimls1d import falling


class Local1D:
    """phi, phi', phi'' of an hbmls.SWIMLS1D at one point, on the support window only."""

    def __init__(self, op, adapt=None):
        if not np.all(np.diff(op.nodes) > 0):
            raise ValueError("nodes must be increasing")
        self.op = op
        self.K = len(op.orders)
        self.adapt = None if adapt is None else dict(
            dict(rows=1.5, cond=1e8, grow=1.15, max=4.0), **adapt)
        self.grown = []                                # support factor used, per call

    def _fit(self, x, dw):
        op = self.op
        a, d = op.alpha, op.delta
        lo = np.searchsorted(op.nodes, x - dw, side="right")
        hi = np.searchsorted(op.nodes, x + dw, side="left")
        nodes = op.nodes[lo:hi]
        t = x - nodes
        if np.any(np.abs(t) < 1e-14 * max(1.0, np.ptp(op.nodes))):
            raise ValueError("evaluation at a node: use the nodal data directly")
        if op.weight == "gauss":
            raise ValueError("Local1D needs the bump weight (compact support)")
        s = (t / dw) ** 2                               # all < 1 inside the window
        one = 1.0 - s
        lw = -a * np.log(np.abs(t)) + 1.0 - 1.0 / one
        g1 = -a / t - 2 * t / (dw ** 2 * one ** 2)
        dg = a / t ** 2 - 2 / (dw ** 2 * one ** 2) - 8 * t ** 2 / (dw ** 4 * one ** 3)
        lw = lw - lw.max()
        w = np.exp(lw)
        keep = w > op.cutoff
        nd = np.repeat(np.nonzero(keep)[0], self.K)
        rr = np.tile(np.array(op.orders), keep.sum())
        rows = (lo + nd) * self.K + np.tile(np.arange(self.K), keep.sum())
        z = (nodes[nd] - x) / d
        E = op.exps[None, :]
        pw = E - rr[:, None]
        A = np.where(pw >= 0, falling(E, rr[:, None]) * z[:, None] ** np.maximum(pw, 0), 0.0)
        W, G1, G2 = w[nd], g1[nd], (g1 * g1 + dg)[nd]
        M = A.shape[1]
        if A.shape[0] < M:
            return None, "fewer local rows than basis functions", A.shape[0], np.inf
        S = 1.0 / np.maximum(np.sqrt(W @ A ** 2), 1e-300)
        A = A * S[None, :]
        sw = np.sqrt(W)
        Q, Rf = np.linalg.qr(sw[:, None] * A, mode="complete")
        Q1, Q2, Rf = Q[:, :M], Q[:, M:], Rf[:M]
        dRf = np.abs(np.diag(Rf))
        if dRf.min() < 1e-13 * dRf.max():
            return None, "local least-squares problem is rank deficient", A.shape[0], np.inf
        sv = np.linalg.svd(Rf, compute_uv=False)
        cond = (sv[0] / sv[-1]) ** 2
        Q2sw = Q2.T * sw[None, :]
        Q1g1 = Q1.T * G1[None, :]
        B0 = np.linalg.solve(Rf, Q1.T * sw[None, :])
        B1 = np.linalg.solve(Rf, (Q1g1 @ Q2) @ Q2sw)
        B2 = np.linalg.solve(Rf, ((Q1.T * G2[None, :]) @ Q2) @ Q2sw - 2 * (Q1g1 @ Q1) @ (Rf @ B1))
        B0, B1, B2 = (S[:, None] * B for B in (B0, B1, B2))
        u0 = B0[0]
        u1 = B0[1] / d + B1[0]
        u2 = 2 * B0[2] / d ** 2 + 2 * B1[1] / d + B2[0]
        sc = op.row_scale[rows]
        return (rows, u0 * sc, u1 * sc, u2 * sc), None, A.shape[0], cond

    def phi(self, x):
        """(rows, phi, phi', phi'') at x: global data-row indices and the three row vectors."""
        dw = self.op.delta
        out, why, nrows, cond = self._fit(x, dw)
        ad = self.adapt
        if ad is not None:
            M = self.op.degree + 1
            while (why is not None or nrows < ad["rows"] * M or cond > ad["cond"]) \
                    and dw < ad["max"] * self.op.delta:
                dw *= ad["grow"]
                out, why, nrows, cond = self._fit(x, dw)
        if why is not None:
            raise np.linalg.LinAlgError(why)
        self.grown.append(dw / self.op.delta)
        return out


@dataclass
class Solution1D:
    nodes: np.ndarray
    z: np.ndarray                       # (y_0, y'_0, y_1, y'_1, ...)
    op: object
    data: np.ndarray
    shape: tuple
    nnz: int
    factor_nnz: int
    times: dict = field(default_factory=dict)
    grown_max: float = 1.0
    ev: object = None
    n_enlarged: int = 0
    _ev_rule: object = None

    @property
    def y(self):
        return self.z[0::2]

    @property
    def dy(self):
        return self.z[1::2]

    def evaluate(self, X):
        """u, u', u'' at the points X (none a node), with the solver's local evaluator.

        A support chosen for the collocation points (e.g. the paper's 1-D table) can hold too few
        data for a fit at points between an end node and the first collocation point.  There
        (post-processing only: the solution data are unchanged) the support is enlarged by the
        boundary rule; `n_enlarged` counts such points."""
        out = np.zeros((3, len(X)))
        for k, x in enumerate(np.atleast_1d(X)):
            try:
                rows, *vals = self.ev.phi(x)
            except np.linalg.LinAlgError:
                if self._ev_rule is None:
                    self._ev_rule = Local1D(self.op, {})
                rows, *vals = self._ev_rule.phi(x)
                self.n_enlarged += 1
            out[:, k] = [v @ self.data[rows] for v in vals]
        return out[0], out[1], out[2]


def _maps(prob, op, mode):
    """data = T z + g as sparse T (R x 2n) and dense g."""
    n = len(op.nodes)
    r_, c_, v_ = [], [], []
    g = np.zeros(op.R)
    for i, xi in enumerate(op.nodes):
        r_ += [op.index(i, 0), op.index(i, 1)]
        c_ += [2 * i, 2 * i + 1]
        v_ += [1.0, 1.0]
        if mode == "embedded":
            pi = prob.p(xi)
            r_ += [op.index(i, 2), op.index(i, 2)]
            c_ += [2 * i, 2 * i + 1]
            v_ += [-prob.r(xi) / pi, -prob.q(xi) / pi]
            g[op.index(i, 2)] = prob.f(xi) / pi
    return sp.csr_matrix((v_, (r_, c_)), shape=(op.R, 2 * n)), g


def _operator(prob, op, ev, X):
    """Sparse Phi (values) and L phi = p phi'' + q phi' + r phi at the points X (len(X) x R)."""
    pr, pc, pv, lv = [], [], [], []
    for k, x in enumerate(X):
        rows, u0, u1, u2 = ev.phi(x)
        pr.append(np.full(len(rows), k)), pc.append(rows), pv.append(u0)
        lv.append(prob.p(x) * u2 + prob.q(x) * u1 + prob.r(x) * u0)
    r, c = np.concatenate(pr), np.concatenate(pc)
    shape = (len(X), op.R)
    return (sp.csr_matrix((np.concatenate(pv), (r, c)), shape=shape),
            sp.csr_matrix((np.concatenate(lv), (r, c)), shape=shape))


def _square_solve(K, b):
    lu = spla.splu(K.tocsc(), permc_spec="COLAMD")
    z = lu.solve(b)
    z = z + lu.solve(b - K @ z)                     # one refinement step
    return z, lu.L.nnz + lu.U.nnz


def solve_collocation(prob, nodes, mode="embedded", degree=4, alpha=None, c_delta=1.25,
                      per_interval=2, kind="gauss", cutoff=1e-32, adapt=True):
    t0 = time.perf_counter()
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    h = np.max(np.diff(nodes))
    alpha = alpha or (4 if mode == "embedded" else 2)
    orders = (0, 1, 2) if mode == "embedded" else (0, 1)
    op = SWIMLS1D(nodes, orders, degree, alpha, c_delta * h, cutoff, weight="bump")
    ev = Local1D(op, {} if adapt else None)
    T, g = _maps(prob, op, mode)
    xs = collocation_points(nodes, per_interval, kind)
    _, Lphi = _operator(prob, op, ev, xs)
    L = (Lphi @ T).tocsr()
    rhs = np.array([prob.f(x) for x in xs]) - Lphi @ g
    C, d = _bc_rows(prob, n)
    K = sp.vstack([sp.csr_matrix(C), L]).tocsr()
    t1 = time.perf_counter()
    z, fnnz = _square_solve(K, np.concatenate([d, rhs]))
    t2 = time.perf_counter()
    return Solution1D(nodes, z, op, T @ z + g, K.shape, K.nnz, fnnz,
                      {"assembly": t1 - t0, "solve": t2 - t1}, max(ev.grown), ev)


def solve_strong(prob, nodes, mode="hermite", degree=4, alpha=None, c_delta=1.75, G=4,
                 cutoff=1e-32, adapt=True):
    t0 = time.perf_counter()
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    h = np.max(np.diff(nodes))
    alpha = alpha or (4 if mode == "embedded" else 2)
    orders = (0, 1, 2) if mode == "embedded" else (0, 1)
    op = SWIMLS1D(nodes, orders, degree, alpha, c_delta * h, cutoff, weight="bump")
    ev = Local1D(op, {} if adapt else None)
    T, g = _maps(prob, op, mode)
    s, w = np.polynomial.legendre.leggauss(G)
    left, half = nodes[:-1], np.diff(nodes)[:, None] / 2
    X = (left[:, None] + half * (s[None, :] + 1)).ravel()
    Wq = (half * w[None, :]).ravel()
    Phi, Lphi = _operator(prob, op, ev, X)
    Psi = (Phi @ T).tocsr()                          # test functions of the unknowns
    Wd = sp.diags(Wq)
    A = (Psi.T @ Wd @ (Lphi @ T)).tocsr()            # A[t, k] = sum_q w psi_t (L psi_k)
    rhs = Psi.T @ (Wq * (np.array([prob.f(x) for x in X]) - Lphi @ g))
    drop = []                                        # tests replaced by the boundary rows
    for i, (a1, b1, _) in ((0, prob.bc_a), (n - 1, prob.bc_b)):
        drop.append(2 * i + 1 if b1 != 0 else 2 * i)
    keep = np.setdiff1d(np.arange(2 * n), drop)
    C, d = _bc_rows(prob, n)
    K = sp.vstack([sp.csr_matrix(C), A[keep]]).tocsr()
    t1 = time.perf_counter()
    z, fnnz = _square_solve(K, np.concatenate([d, rhs[keep]]))
    t2 = time.perf_counter()
    return Solution1D(nodes, z, op, T @ z + g, K.shape, K.nnz, fnnz,
                      {"assembly": t1 - t0, "solve": t2 - t1}, max(ev.grown), ev)


def _vci_correct(Psi, dPsi, X, Wq, nodes, ends, K, support_tol):
    """VCI (Chen, Hillman & Rueter 2013) on sparse test functions: for each test column t, dPsi_t
    += sum_l eta_l g_l on its support, so that sum_q w (dPsi~_t g + Psi_t g') = [g Psi_t]_a^b for
    every monomial g of degree <= K (g centred and scaled on the support).  `ends` = (Psi(a), Psi(b))
    per column.  Support: the quadrature points where |Psi_t| or |Psi_t'| exceeds support_tol x
    its maximum (0: everywhere the column is nonzero, i.e. its compact support)."""
    Pc, dPc = Psi.tocsc(), dPsi.tocsc()
    a, b = nodes[0], nodes[-1]
    ls = np.arange(K + 1)
    add_r, add_c, add_v = [], [], []
    for t in range(Psi.shape[1]):
        r0, v0 = Pc.indices[Pc.indptr[t]:Pc.indptr[t + 1]], Pc.data[Pc.indptr[t]:Pc.indptr[t + 1]]
        r1, v1 = dPc.indices[dPc.indptr[t]:dPc.indptr[t + 1]], dPc.data[dPc.indptr[t]:dPc.indptr[t + 1]]
        rows = np.union1d(r0, r1)
        f0 = np.zeros(len(rows)); f0[np.searchsorted(rows, r0)] = v0
        f1 = np.zeros(len(rows)); f1[np.searchsorted(rows, r1)] = v1
        if support_tol > 0:
            m = (np.abs(f0) > support_tol * np.abs(f0).max()) | (np.abs(f1) > support_tol * np.abs(f1).max())
            rows, f0, f1 = rows[m], f0[m], f1[m]
        xs, ws = X[rows], Wq[rows]
        xc, L = 0.5 * (xs.min() + xs.max()), max(0.5 * np.ptp(xs), 1e-300)
        tt = (xs - xc) / L
        T = tt[:, None] ** ls[None, :]
        dT = np.where(ls > 0, ls * tt[:, None] ** np.maximum(ls - 1, 0), 0.0) / L
        bnd = ends[1][t] * ((b - xc) / L) ** ls - ends[0][t] * ((a - xc) / L) ** ls
        rhs = bnd - (ws * f0) @ dT - (ws * f1) @ T
        M = (T * ws[:, None]).T @ T
        eta = np.linalg.lstsq(M, rhs, rcond=None)[0] if len(rows) <= K else np.linalg.solve(M, rhs)
        add_r.append(rows), add_c.append(np.full(len(rows), t)), add_v.append(T @ eta)
    corr = sp.csr_matrix((np.concatenate(add_v), (np.concatenate(add_r), np.concatenate(add_c))),
                         shape=dPsi.shape)
    return (dPsi + corr).tocsr()


def solve_weak(prob, dp, nodes, mode="hermite", degree=4, alpha=None, c_delta=2.0, G=4,
               form="weak", vci_degree=None, vci_support_tol=0.0, cutoff=1e-32, adapt=True, split=False):
    """Weak-form Galerkin (integration by parts) on the bump-weighted SWIMLS trial space, sparse.
    Tests = trial shape functions of the unknowns (psi_t = sum_j T_jt phi_j, as in solve_strong);
    G Gauss points per node interval; form "vci" corrects the test derivatives in the stiffness term
    (K = vci_degree, default m).  Two tests replaced by the boundary rows, as in galerkin.py.
    split=True: G Gauss points on each piece of the node intervals cut at the support edges x_j +- delta
    (the bump is C-infinity but not analytic there, so plain Gauss rules converge slowly across them)."""
    t0 = time.perf_counter()
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    h = np.max(np.diff(nodes))
    alpha = alpha or (4 if mode == "embedded" else 2)
    orders = (0, 1, 2) if mode == "embedded" else (0, 1)
    op = SWIMLS1D(nodes, orders, degree, alpha, c_delta * h, cutoff, weight="bump")
    ev = Local1D(op, {} if adapt else None)
    T, g = _maps(prob, op, mode)
    s, w = np.polynomial.legendre.leggauss(G)
    edges = nodes
    if split:
        e = np.concatenate([nodes, nodes - op.delta, nodes + op.delta])
        e = np.unique(np.round(e[(e >= nodes[0]) & (e <= nodes[-1])] / h, 12) * h)
        edges = e[np.concatenate([[True], np.diff(e) > 1e-9 * h])]
    left, half = edges[:-1], np.diff(edges)[:, None] / 2
    X = (left[:, None] + half * (s[None, :] + 1)).ravel()
    Wq = (half * w[None, :]).ravel()
    j = np.clip(np.searchsorted(nodes, X), 1, n - 1)          # nearest node, O(len(X) log n) memory O(len(X))
    if np.min(np.minimum(np.abs(X - nodes[j - 1]), np.abs(X - nodes[j]))) < 1e-12 * h:
        raise ValueError("quadrature point on a node")
    pr, pc, v0, v1 = [], [], [], []
    for k, x in enumerate(X):
        rows, u0, u1, _ = ev.phi(x)
        pr.append(np.full(len(rows), k)), pc.append(rows), v0.append(u0), v1.append(u1)
    r, c = np.concatenate(pr), np.concatenate(pc)
    Phi = sp.csr_matrix((np.concatenate(v0), (r, c)), shape=(len(X), op.R))
    dPhi = sp.csr_matrix((np.concatenate(v1), (r, c)), shape=(len(X), op.R))
    Psi, dPsi = (Phi @ T).tocsr(), (dPhi @ T).tocsr()      # trial = test functions of the unknowns
    p = np.array([prob.p(x) for x in X]); q = np.array([prob.q(x) for x in X])
    rr = np.array([prob.r(x) for x in X]); f = np.array([prob.f(x) for x in X])
    dpv = np.array([dp(x) for x in X])
    u_g, du_g = Phi @ g, dPhi @ g                          # affine part of the embedded trial space
    # interpolation: psi_t(a) = 1 only for y_0, psi_t(b) = 1 only for y_{n-1}
    ea, eb = np.zeros(2 * n), np.zeros(2 * n)
    ea[0], eb[2 * (n - 1)] = 1.0, 1.0
    dPsi_v = dPsi
    t_vci = 0.0
    if form == "vci":
        tv = time.perf_counter()
        dPsi_v = _vci_correct(Psi, dPsi, X, Wq, nodes, (ea, eb),
                              degree if vci_degree is None else vci_degree, vci_support_tol)
        t_vci = time.perf_counter() - tv
    elif form != "weak":
        raise ValueError(form)
    Wd = sp.diags(Wq)
    # sum_q w [ -p v' u' + (q - p') v u' + r v u ] + [p u' v]_a^b = sum_q w f v
    A = (-(dPsi_v.T @ (Wd @ sp.diags(p)) @ dPsi) + Psi.T @ (Wd @ sp.diags(q - dpv)) @ dPsi
         + Psi.T @ (Wd @ sp.diags(rr)) @ Psi).tolil()
    A[0, 1] -= prob.p(nodes[0])                            # u'(a) = z_1, test y_0
    A[2 * (n - 1), 2 * (n - 1) + 1] += prob.p(nodes[-1])
    rhs = Psi.T @ (Wq * f) - (-(dPsi_v.T @ (Wq * p * du_g)) + Psi.T @ (Wq * (q - dpv) * du_g)
                             + Psi.T @ (Wq * rr * u_g))
    drop = []
    for i, (a1, b1, _) in ((0, prob.bc_a), (n - 1, prob.bc_b)):
        drop.append(2 * i + 1 if b1 != 0 else 2 * i)
    keep = np.setdiff1d(np.arange(2 * n), drop)
    C, d = _bc_rows(prob, n)
    K = sp.vstack([sp.csr_matrix(C), A.tocsr()[keep]]).tocsr()
    t1 = time.perf_counter()
    z, fnnz = _square_solve(K, np.concatenate([d, rhs[keep]]))
    t2 = time.perf_counter()
    sol = Solution1D(nodes, z, op, T @ z + g, K.shape, K.nnz, fnnz,
                     {"assembly": t1 - t0, "solve": t2 - t1, "vci": t_vci}, max(ev.grown), ev)
    return sol
