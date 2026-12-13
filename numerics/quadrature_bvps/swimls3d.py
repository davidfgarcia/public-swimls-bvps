"""SWIMLS collocation for Delta u = f in 3-D: the unit ball and the unit cube (Q-E13).

The 2-D construction (hbmls.SWIMLS2D + quadrature_bvps.rows2d.RowEval2D, sparse2d) carried over
to three variables without change of method:

- data at every node: Hermite {u, u_x, u_y, u_z} (alpha = 2) or embedded {u, grad u, Delta u}
  with Delta u from the PDE (alpha = 4); local basis ((y - x)/delta)^e, |e| <= m, columns
  equilibrated, data rows scaled by delta^order;
- weight |x - x_j|^-alpha psi(dx^2/dx_w^2) psi(dy^2/dy_w^2) psi(dz^2/dz_w^2), the tensor bump
  psi(s) = exp(1 - 1/(1 - s)), half-widths dw = (delta, delta, delta);
- the boundary rule of 2-D: a point whose local fit has fewer than 1.5 dim P_m rows, is rank
  deficient or has cond G > 1e8 gets the half-widths that cross the boundary box enlarged by
  1.15 until it passes (at most 4 delta);
- rows u, grad u, Delta u in the projector form of rows2d (Householder reflectors, no
  cancellation), one local QR per point;
- least squares with CHOLMOD (corrected semi-normal equations), hard Dirichlet constraints.

Ball (`solve_ball`): nodes = the grid of spacing h = 2/(n - 1) strictly inside (r < 1 - 0.3h)
plus quasi-uniform (spherical Fibonacci) nodes on the sphere at spacing ~h.  Hard constraints at
the boundary nodes: u = g and the tangential gradient; the normal derivative is the one unknown
left there (as `sparse2d.solve_disk(hard=True)`).  Rows: Delta u_h = f on the grid of spacing h/2
(offset h/4) inside the ball; u_h = g at 2 nb Fibonacci points on the sphere, weight 1/h^2.
Cube (`solve_cube`): grid nodes, u and the tangential derivatives hard on the faces (as
`sparse2d.solve_square`); Delta u_h = f at 2 x 2 x 2 Gauss points per cell; u_h = g at 2 x 2 Gauss
points per boundary face cell, weight 1/h^2.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack, solve_triangular
from scipy.spatial import cKDTree

from .sparse2d import lsq_solve

SYMBOLS = {"u": 0, "dx": 1, "dy": 1, "dz": 1, "lap": 2}
GAUSS2 = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))


def exponents3(m):
    return np.array([(a, b, t - a - b) for t in range(m + 1) for a in range(t, -1, -1)
                     for b in range(t - a, -1, -1)], dtype=int)


def _falling(e, r):
    out = np.ones(np.broadcast(e, r).shape)
    for t in range(int(np.max(r)) if np.size(r) else 0):
        out = np.where(r > t, out * (e - t), out)
    return out


class SWIMLS3D:
    """Node data layout and local basis rows (no evaluation; see RowEval3D)."""

    def __init__(self, nodes, symbols=("u", "dx", "dy", "dz"), degree=4, alpha=2, delta=0.1,
                 cutoff=1e-16):
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
        self.symbols = tuple(symbols)
        self.degree, self.alpha, self.delta, self.cutoff = degree, alpha, float(delta), cutoff
        K, N = len(self.symbols), len(self.nodes)
        self.K = K
        self.row_node = np.repeat(np.arange(N), K)
        self.row_sym = np.tile(np.arange(K), N)
        self.row_order = np.array([SYMBOLS[s] for s in self.symbols])[self.row_sym]
        self.R = N * K
        self.exps = exponents3(degree)
        self.M = len(self.exps)
        self.idx = {tuple(e): i for i, e in enumerate(self.exps)}
        self.row_scale = self.delta ** self.row_order.astype(float)
        terms = {"u": [(0, 0, 0)], "dx": [(1, 0, 0)], "dy": [(0, 1, 0)], "dz": [(0, 0, 1)],
                 "lap": [(2, 0, 0), (0, 2, 0), (0, 0, 2)]}
        self._terms = [terms[s] for s in self.symbols]

    def _rows(self, z, sym):
        """Rows of the symbols `sym` at offsets z = (x_j - x)/delta, scaled by delta^order."""
        E = self.exps[None, :, :]
        out = np.zeros((len(z), self.M))
        for s, terms in enumerate(self._terms):
            sel = sym == s
            if not sel.any():
                continue
            zs = z[sel][:, None, :]
            acc = np.zeros((sel.sum(), self.M))
            for beta in terms:
                b = np.array(beta)[None, None, :]
                pw = E - b
                ff = np.prod(_falling(E, b), axis=2)
                mon = np.prod(np.where(pw >= 0, zs ** np.maximum(pw, 0), 0.0), axis=2)
                acc += np.where(np.all(pw >= 0, axis=2), ff * mon, 0.0)
            out[sel] = acc
        return out


class RowEval3D:
    """Value, gradient and Laplacian rows of a SWIMLS3D operator, tensor bump weight."""

    def __init__(self, op, adapt=None):
        self.op = op
        self.adapt = None if adapt is None else dict(
            dict(rows=1.5, cond=1e8, grow=1.15, max=4.0, box=(0.0, 1.0)), **adapt)
        reach = op.delta * (self.adapt["max"] if self.adapt else 1.0)
        self.reach = reach
        self.tree = cKDTree(op.nodes)
        e = op.idx
        self.i0 = e[(0, 0, 0)]
        self.ek = (e[(1, 0, 0)], e[(0, 1, 0)], e[(0, 0, 1)])
        self.e2k = (e[(2, 0, 0)], e[(0, 2, 0)], e[(0, 0, 2)])
        self.grown = []
        self.conds = []

    def _weights(self, cand, t, r2, dw):
        op = self.op
        a = op.alpha
        u = t * t / dw[None, :] ** 2
        inside = np.all(u < 1.0, axis=1)
        L = 1.0 - 1.0 / np.maximum(1.0 - u, 1e-300)
        lw = np.where(inside, -0.5 * a * np.log(r2) + L.sum(axis=1), -np.inf)
        lw -= lw[inside].max()
        w = np.exp(lw)
        ok = inside & (w > op.cutoff)
        loc = np.nonzero(ok)[0]                          # local candidate indices kept
        K = op.K
        keep = (cand[loc][:, None] * K + np.arange(K)[None, :]).ravel()   # global data rows
        li = np.repeat(loc, K)
        tk, r2k = t[li], r2[li]
        g = -a * tk / r2k[:, None]
        dkk = [-a * (1.0 / r2k - 2 * tk[:, k] ** 2 / r2k ** 2) for k in range(3)]
        e2 = dw[None, :] ** 2
        om = 1.0 - tk * tk / e2
        L1, L2 = -1.0 / om ** 2, -2.0 / om ** 3
        g = g + L1 * 2 * tk / e2
        dkk = [x + L2[:, k] * (2 * tk[:, k] / e2[0, k]) ** 2 + L1[:, k] * 2 / e2[0, k]
               for k, x in enumerate(dkk)]
        return keep, li, w[li], g, dkk

    def _fit(self, cand, t, r2, dw, need_cond):
        op = self.op
        keep, li, W, g, dkk = self._weights(cand, t, r2, dw)
        h = [g[:, k] * g[:, k] + dkk[k] for k in range(3)]
        A = op._rows(-t[li] / op.delta, op.row_sym[keep])
        S = 1.0 / np.maximum(np.sqrt(W @ A ** 2), 1e-300)
        A = A * S[None, :]
        sw = np.sqrt(W)
        Rk, M = A.shape
        fit = dict(keep=keep, g=g, h=h, S=S, sw=sw, Rk=Rk, M=M, cond=np.nan)
        if Rk < M:
            return fit, "fewer local rows than basis functions"
        qr, tau, _, info = lapack.dgeqrf(sw[:, None] * A)
        if info:
            raise np.linalg.LinAlgError("dgeqrf failed")
        Rf = np.triu(qr[:M, :M])
        fit.update(qr=qr, tau=tau, Rf=Rf)
        dR = np.abs(np.diag(Rf))
        if dR.min() < 1e-13 * dR.max():
            return fit, "local least-squares problem is rank deficient"
        if need_cond:
            sv = np.linalg.svd(Rf, compute_uv=False)
            fit["cond"] = (sv[0] / sv[-1]) ** 2
        return fit, None

    def _local(self, x):
        op = self.op
        x = np.asarray(x, dtype=float)
        cand = np.asarray(self.tree.query_ball_point(x, self.reach * (1 + 1e-12), p=np.inf),
                          dtype=int)
        t = x[None, :] - op.nodes[cand]
        r2 = np.sum(t * t, axis=1)
        if np.any(r2 < 1e-28):
            raise ValueError("evaluation at a node: use the nodal data directly")
        dw = np.full(3, op.delta)
        ad = self.adapt
        fit, why = self._fit(cand, t, r2, dw, ad is not None)
        if ad is not None:
            lo, hi = ad["box"]
            while (why is not None or fit["Rk"] < ad["rows"] * fit["M"]
                   or fit["cond"] > ad["cond"]) and dw.max() < ad["max"] * op.delta:
                cross = (x - dw < lo) | (x + dw > hi)
                if not cross.any():
                    cross[:] = True
                dw = np.where(cross, dw * ad["grow"], dw)
                fit, why = self._fit(cand, t, r2, dw, True)
        if why is not None:
            raise np.linalg.LinAlgError(why)
        self.grown.append(dw.max() / op.delta)
        self.conds.append(fit["cond"])
        qr, tau, Rk, M = fit["qr"], fit["tau"], fit["Rk"], fit["M"]
        Q1, _, _ = lapack.dorgqr(qr[:, :M].copy(), tau)
        lwork = 64 * max(1, Rk)

        def P(y):
            z, _, info = lapack.dormqr("L", "T", qr, tau, y.reshape(-1, 1).copy(order="F"), lwork)
            z[:M] = 0.0
            out, _, info2 = lapack.dormqr("L", "N", qr, tau, z, lwork)
            if info or info2:
                raise np.linalg.LinAlgError("dormqr failed")
            return out[:, 0]

        keep = fit["keep"]
        return dict(keep=keep, g=fit["g"], h=fit["h"], S=fit["S"], sw=fit["sw"], Rf=fit["Rf"],
                    Q1=Q1, P=P, scale=op.row_scale[keep], d=op.delta)

    def rows(self, x, want=("u", "lap")):
        """{name: row over the local data rows} and their global indices; names u, dx, dy, dz,
        lap."""
        L = self._local(x)
        Q1, P, sw, S, Rf, g, d = L["Q1"], L["P"], L["sw"], L["S"], L["Rf"], L["g"], L["d"]
        M = Q1.shape[1]

        def a_of(j):
            c = np.zeros(M)
            c[j] = S[j]
            return solve_triangular(Rf, c, trans="T")

        def b0(j):
            return (Q1 @ a_of(j)) * sw

        def bk(k, j):
            return P(g[:, k] * (Q1 @ a_of(j))) * sw

        out = {}
        if "u" in want:
            out["u"] = b0(self.i0)
        for k, name in enumerate(("dx", "dy", "dz")):
            if name in want:
                out[name] = b0(self.ek[k]) / d + bk(k, self.i0)
        if "lap" in want:
            q = Q1 @ a_of(self.i0)
            row = np.zeros_like(sw)
            for k in range(3):
                row += 2 * b0(self.e2k[k]) / d ** 2 + 2 * bk(k, self.ek[k]) / d
                inner = Q1 @ (Q1.T @ (g[:, k] * q))
                row += (P(L["h"][k] * q) - 2 * P(g[:, k] * inner)) * sw
            out["lap"] = row
        return L["keep"], {k: v * L["scale"] for k, v in out.items()}


class _Builder3D:
    """Sparse rows over the 4N unknowns (u, u_x, u_y, u_z per node)."""

    def __init__(self, op, mode, fvals):
        self.op, self.N = op, len(op.nodes)
        sym = np.array(op.symbols)[op.row_sym]
        col = np.full(op.R, -1)
        for j, s in enumerate(("u", "dx", "dy", "dz")):
            col = np.where(sym == s, 4 * op.row_node + j, col)
        self.col = col
        self.const = np.zeros(op.R)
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

    def matrix(self):
        r, c, v = (np.concatenate(a) for a in (self.r, self.c, self.v))
        return sp.csr_matrix((v, (r, c)), shape=(len(self.rhs), 4 * self.N)), np.array(self.rhs)


@dataclass
class Solution3D:
    nodes: np.ndarray
    z: np.ndarray                 # (u, u_x, u_y, u_z) per node
    op: SWIMLS3D
    data: np.ndarray
    shape: tuple
    nnz: int
    times: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    ev: object = None

    @property
    def u(self):
        return self.z[0::4]

    def evaluate(self, X):
        """u_h at points X (not nodes), with the solver's evaluator (same supports and rule)."""
        out = np.zeros(len(X))
        for k, x in enumerate(np.asarray(X, dtype=float)):
            keep, R = self.ev.rows(x, ("u",))
            out[k] = R["u"] @ self.data[keep]
        return out


def _finish(B, op, fixed, slopes, method, times, nodes, ev):
    """Eliminate hard constraints (fixed values; slopes: node k -> (normal, tangential part),
    replacing its gradient by tangential part + s_k normal) and solve the least squares."""
    t0 = time.perf_counter()
    A, b = B.matrix()
    n4 = A.shape[1]
    z0 = np.zeros(n4)
    for i, v in fixed.items():
        z0[i] = v
    removed = np.zeros(n4, bool)
    removed[list(fixed)] = True
    for k in slopes:
        removed[4 * k + 1: 4 * k + 4] = True
    free = np.nonzero(~removed)[0]
    rows = list(free)
    cols = list(range(len(free)))
    vals = [1.0] * len(free)
    ncol = len(free)
    for k, (nu, off) in slopes.items():
        z0[4 * k + 1: 4 * k + 4] += off
        rows += [4 * k + 1, 4 * k + 2, 4 * k + 3]
        cols += [ncol] * 3
        vals += list(nu)
        ncol += 1
    Z = sp.csr_matrix((vals, (rows, cols)), shape=(n4, ncol))
    b = b - A @ z0
    Af = (A @ Z).tocsr()
    times["matrix"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    w, info = lsq_solve(Af, b, method)
    times["solve"] = time.perf_counter() - t0
    z = z0 + Z @ w
    data = np.zeros(op.R)
    c = B.col
    data[c >= 0] = z[c[c >= 0]]
    data += B.const
    return Solution3D(nodes, z, op, data, Af.shape, Af.nnz, times, info, ev)


def fibonacci_sphere(n, offset=0.5):
    i = np.arange(n) + offset
    zc = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0.0, 1 - zc * zc))
    th = np.pi * (3 - np.sqrt(5.0)) * i
    return np.c_[r * np.cos(th), r * np.sin(th), zc]


def ball_nodes(n, gap=0.3):
    """Grid of spacing h = 2/(n - 1) strictly inside the ball (r < 1 - gap h) and spherical
    Fibonacci nodes on the sphere with area ~h^2 each.  (nodes, is_boundary, h)."""
    t = np.linspace(-1.0, 1.0, n)
    h = t[1] - t[0]
    P = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    inner = P[np.linalg.norm(P, axis=1) < 1.0 - gap * h]
    nb = max(12, int(np.ceil(4 * np.pi / h ** 2)))
    bnd = fibonacci_sphere(nb)
    nodes = np.vstack([inner, bnd])
    return nodes, np.r_[np.zeros(len(inner), bool), np.ones(nb, bool)], h


def _syms(mode):
    return ("u", "dx", "dy", "dz") if mode == "hermite" else ("u", "dx", "dy", "dz", "lap")


def solve_ball(f, g, n, mode="hermite", degree=4, alpha=None, c_delta=1.75, cutoff=1e-16,
               adapt=None, method="cholmod", oversample=2):
    """f(x, y, z), g(x, y, z) -> (u, u_x, u_y, u_z) (exact solution: boundary data)."""
    times = {}
    nodes, isb, h = ball_nodes(n)
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS3D(nodes, _syms(mode), degree, alpha, c_delta * h, cutoff)
    ev = RowEval3D(op, None if adapt is None else dict(dict(box=(-1.0, 1.0)), **adapt))
    B = _Builder3D(op, mode, np.array([f(*p) for p in nodes]))
    t0 = time.perf_counter()
    hs = h / oversample
    tt = np.arange(-1.0 + hs / 2, 1.0, hs)
    C = np.stack(np.meshgrid(tt, tt, tt, indexing="ij"), axis=-1).reshape(-1, 3)
    C = C[np.linalg.norm(C, axis=1) < 1.0]
    for x in C:
        keep, R = ev.rows(x, ("lap",))
        B.add(keep, R["lap"], f(*x))
    fixed, slopes = {}, {}
    for k in np.nonzero(isb)[0]:
        x = nodes[k]
        gu, *gg = g(*x)
        fixed[4 * k] = gu
        nu = x / np.linalg.norm(x)
        gg = np.array(gg)
        slopes[k] = (nu, gg - (gg @ nu) * nu)
    nb = int(isb.sum())
    wb = 1.0 / h ** 2
    for x in fibonacci_sphere(2 * nb, offset=0.25):
        keep, R = ev.rows(x, ("u",))
        B.add(keep, R["u"], g(*x)[0], wb)
    times["rows"] = time.perf_counter() - t0
    sol = _finish(B, op, fixed, slopes, method, times, nodes, ev)
    sol.info.update(h=h, n_nodes=len(nodes), n_boundary=nb, n_colloc=len(C),
                    grown_max=max(ev.grown), cond_max=np.nanmax(ev.conds) if ev.conds else np.nan)
    return sol


def solve_cube(f, g, n, mode="hermite", degree=4, alpha=None, c_delta=1.75, cutoff=1e-16,
               adapt=None, method="cholmod"):
    times = {}
    t = np.linspace(0.0, 1.0, n)
    h = t[1] - t[0]
    nodes = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    alpha = alpha or (2 if mode == "hermite" else 4)
    op = SWIMLS3D(nodes, _syms(mode), degree, alpha, c_delta * h, cutoff)
    ev = RowEval3D(op, None if adapt is None else dict(dict(box=(0.0, 1.0)), **adapt))
    B = _Builder3D(op, mode, np.array([f(*p) for p in nodes]))
    fixed = {}
    for k, x in enumerate(nodes):
        on = (x == 0.0) | (x == 1.0)
        if on.any():
            gu, *gg = g(*x)
            fixed[4 * k] = gu
            for j in range(3):          # derivative along j is tangential if some other axis is on
                if (on & (np.arange(3) != j)).any():
                    fixed[4 * k + 1 + j] = gg[j]
    t0 = time.perf_counter()
    s = np.array(GAUSS2)
    off = np.stack(np.meshgrid(s, s, s, indexing="ij"), axis=-1).reshape(-1, 3)
    cells = np.stack(np.meshgrid(t[:-1], t[:-1], t[:-1], indexing="ij"), axis=-1).reshape(-1, 3)
    C = (cells[:, None, :] + h * off[None, :, :]).reshape(-1, 3)
    for x in C:
        keep, R = ev.rows(x, ("lap",))
        B.add(keep, R["lap"], f(*x))
    wb = 1.0 / h ** 2
    s2 = np.stack(np.meshgrid(s, s, indexing="ij"), axis=-1).reshape(-1, 2)
    face = np.stack(np.meshgrid(t[:-1], t[:-1], indexing="ij"), axis=-1).reshape(-1, 2)
    F2 = (face[:, None, :] + h * s2[None, :, :]).reshape(-1, 2)
    for ax in range(3):
        for v in (0.0, 1.0):
            pts = np.insert(F2, ax, v, axis=1)
            for x in pts:
                keep, R = ev.rows(x, ("u",))
                B.add(keep, R["u"], g(*x)[0], wb)
    times["rows"] = time.perf_counter() - t0
    sol = _finish(B, op, fixed, {}, method, times, nodes, ev)
    sol.info.update(h=h, n_nodes=len(nodes), n_colloc=len(C), grown_max=max(ev.grown),
                    cond_max=np.nanmax(ev.conds) if ev.conds else np.nan)
    return sol
