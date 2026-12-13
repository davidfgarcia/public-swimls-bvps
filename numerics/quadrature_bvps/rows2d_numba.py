"""Compiled (numba) batch version of the row-mode evaluator `rows2d.RowEval2D` (Q-E12).

Same rows, same arithmetic: the bump weights (circular or tensor) with the boundary support
rule (`adapt`), column equilibration, an unblocked Householder QR in the LAPACK convention
(dlarfg), Q1, Q1^T and P = Q2 Q2^T applied with the reflectors (Q1 is never formed), and the value / gradient / Laplacian rows of
`RowEval2D.rows`.  Differences against the Python path are therefore rounding only (blocked vs
unblocked QR, summation order); tests/test_rows2d_numba.py checks this.

Differences in organisation:
- all evaluation points are processed in one compiled call (`RowEval2DNumba.batch`), and the
  result is a CSR-like block of rows (ptr, data-row indices, values per quantity);
- the nodes inside a support are found with a uniform cell grid instead of a sweep over all
  N nodes (the Python path is O(N) per point, i.e. O(N^2) per assembly).
Only the compact (bump) weights are implemented; the Gaussian weight stays on the Python path.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

_SYMCODE = {"u": 0, "dx": 1, "dy": 2, "lap": 3}


# ----------------------------------------------------------------------------- kernels
@njit(cache=True)
def _house_qr(A, tau):
    """In-place Householder QR (LAPACK dgeqr2 / dlarfg convention) of the matrix stored
    transposed (A[c] is column c): R^T in the lower triangle, reflector vectors (v_0 = 1
    implicit) in the rows to the right of the diagonal."""
    n, m = A.shape
    for j in range(n):
        alpha = A[j, j]
        xn = 0.0
        for i in range(j + 1, m):
            xn += A[j, i] * A[j, i]
        xn = math.sqrt(xn)
        if xn == 0.0:
            tau[j] = 0.0
            continue
        beta = -math.copysign(math.hypot(alpha, xn), alpha)
        tau[j] = (beta - alpha) / beta
        sc = 1.0 / (alpha - beta)
        for i in range(j + 1, m):
            A[j, i] *= sc
        A[j, j] = beta
        for c in range(j + 1, n):
            s = A[c, j]
            for i in range(j + 1, m):
                s += A[j, i] * A[c, i]
            s *= tau[j]
            A[c, j] -= s
            for i in range(j + 1, m):
                A[c, i] -= s * A[j, i]


@njit(cache=True)
def _apply_qt(qr, tau, M, y):
    """y <- Q^T y (in place) with the first M reflectors."""
    m = qr.shape[1]
    for j in range(M):
        if tau[j] == 0.0:
            continue
        s = y[j]
        for i in range(j + 1, m):
            s += qr[j, i] * y[i]
        s *= tau[j]
        y[j] -= s
        for i in range(j + 1, m):
            y[i] -= s * qr[j, i]


@njit(cache=True)
def _apply_q(qr, tau, M, y):
    """y <- Q y (in place)."""
    m = qr.shape[1]
    for j in range(M - 1, -1, -1):
        if tau[j] == 0.0:
            continue
        s = y[j]
        for i in range(j + 1, m):
            s += qr[j, i] * y[i]
        s *= tau[j]
        y[j] -= s
        for i in range(j + 1, m):
            y[i] -= s * qr[j, i]


@njit(cache=True)
def _proj2(qr, tau, M, y, out):
    """out = Q2 Q2^T y."""
    for i in range(y.shape[0]):
        out[i] = y[i]
    _apply_qt(qr, tau, M, out)
    for i in range(M):
        out[i] = 0.0
    _apply_q(qr, tau, M, out)


@njit(cache=True)
def _monorow(z0, z1, s, exps, out):
    """Row of symbol s (0 u, 1 dx, 2 dy, 3 lap) of the monomials (z0^e0 z1^e1) at z
    (powers by repeated multiplication)."""
    M = exps.shape[0]
    p0 = np.empty(16)
    p1 = np.empty(16)
    p0[0] = 1.0
    p1[0] = 1.0
    for k in range(1, 16):
        p0[k] = p0[k - 1] * z0
        p1[k] = p1[k - 1] * z1
    for c in range(M):
        e0, e1 = exps[c, 0], exps[c, 1]
        if s == 0:
            out[c] = p0[e0] * p1[e1]
        elif s == 1:
            out[c] = e0 * p0[e0 - 1] * p1[e1] if e0 >= 1 else 0.0
        elif s == 2:
            out[c] = e1 * p0[e0] * p1[e1 - 1] if e1 >= 1 else 0.0
        else:
            v = 0.0
            if e0 >= 2:
                v += e0 * (e0 - 1) * p0[e0 - 2] * p1[e1]
            if e1 >= 2:
                v += e1 * (e1 - 1) * p0[e0] * p1[e1 - 2]
            out[c] = v


@njit(cache=True)
def _fit(x, cand, nodes, symcodes, exps, alpha, delta, cutoff, tensor, dw0, dw1, need_cond,
         cond_thr):
    """Local fit at x with half-widths (dw0, dw1).  Returns (status, nk, keepnode, keepsym,
    qr, tau, Rdiag ok, S, sw, g, h, cond).  status: 0 ok, 1 too few rows, 2 rank deficient,
    3 no node inside."""
    K = symcodes.shape[0]
    M = exps.shape[0]
    nc = cand.shape[0]
    lw = np.empty(nc)
    ins = np.zeros(nc, dtype=np.bool_)
    lmax = -np.inf
    for q in range(nc):
        j = cand[q]
        t0 = x[0] - nodes[j, 0]
        t1 = x[1] - nodes[j, 1]
        r2 = t0 * t0 + t1 * t1
        if tensor:
            u0 = t0 * t0 / (dw0 * dw0)
            u1 = t1 * t1 / (dw1 * dw1)
            if u0 < 1.0 and u1 < 1.0:
                ins[q] = True
                L = (1.0 - 1.0 / max(1.0 - u0, 1e-300)) + (1.0 - 1.0 / max(1.0 - u1, 1e-300))
                lw[q] = -0.5 * alpha * math.log(r2) + L
        else:
            u0 = r2 / (dw0 * dw0)
            if u0 < 1.0:
                ins[q] = True
                lw[q] = -0.5 * alpha * math.log(r2) + (1.0 - 1.0 / max(1.0 - u0, 1e-300))
        if ins[q] and lw[q] > lmax:
            lmax = lw[q]
    # kept nodes (w > cutoff after normalisation), in node order (cand is sorted)
    kn = np.empty(nc, dtype=np.int64)
    wk = np.empty(nc)
    nn = 0
    for q in range(nc):
        if ins[q]:
            w = math.exp(lw[q] - lmax)
            if w > cutoff:
                kn[nn] = cand[q]
                wk[nn] = w
                nn += 1
    Rk = nn * K
    keepnode = np.empty(Rk, dtype=np.int64)
    keepsym = np.empty(Rk, dtype=np.int64)
    W = np.empty(Rk)
    g = np.empty((Rk, 2))
    h = np.empty((Rk, 2))
    A = np.empty((M, Rk))                      # transposed: column c of A is A[c]
    row = np.empty(M)
    for a in range(nn):
        j = kn[a]
        t0 = x[0] - nodes[j, 0]
        t1 = x[1] - nodes[j, 1]
        r2 = t0 * t0 + t1 * t1
        tk = (t0, t1)
        gg = np.empty(2)
        dk = np.empty(2)
        for k in range(2):
            gg[k] = -alpha * tk[k] / r2
            dk[k] = -alpha * (1.0 / r2 - 2 * tk[k] ** 2 / r2 ** 2)
        if tensor:
            for k in range(2):
                e2 = dw0 * dw0 if k == 0 else dw1 * dw1
                om = 1.0 - tk[k] * tk[k] / e2
                L1 = -1.0 / om ** 2
                L2 = -2.0 / om ** 3
                gg[k] = gg[k] + L1 * 2 * tk[k] / e2
                dk[k] = dk[k] + L2 * (2 * tk[k] / e2) ** 2 + L1 * 2 / e2
        else:
            e = dw0
            om = 1.0 - r2 / e ** 2
            L1 = -1.0 / om ** 2
            L2 = -2.0 / om ** 3
            for k in range(2):
                gg[k] = gg[k] + (L1 * 2 / e ** 2) * tk[k]
                dk[k] = dk[k] + L2 * (2 * tk[k] / e ** 2) ** 2 + L1 * 2 / e ** 2
        for s in range(K):
            r = a * K + s
            keepnode[r] = j
            keepsym[r] = s
            W[r] = wk[a]
            g[r, 0], g[r, 1] = gg[0], gg[1]
            h[r, 0] = gg[0] * gg[0] + dk[0]
            h[r, 1] = gg[1] * gg[1] + dk[1]
            _monorow(-t0 / delta, -t1 / delta, symcodes[s], exps, row)
            for c in range(M):
                A[c, r] = row[c]
    S = np.empty(M)
    for c in range(M):
        s2 = 0.0
        for r in range(Rk):
            s2 += W[r] * A[c, r] ** 2
        S[c] = 1.0 / max(math.sqrt(s2), 1e-300)
    sw = np.sqrt(W)
    tau = np.zeros(M)
    cond = np.nan
    if nn == 0:
        return 3, Rk, keepnode, keepsym, A, tau, S, sw, g, h, cond
    if Rk < M:
        return 1, Rk, keepnode, keepsym, A, tau, S, sw, g, h, cond
    for r in range(Rk):
        for c in range(M):
            A[c, r] = sw[r] * A[c, r] * S[c]
    _house_qr(A, tau)
    dmin, dmax = np.inf, 0.0
    for c in range(M):
        d = abs(A[c, c])
        dmin = min(dmin, d)
        dmax = max(dmax, d)
    if dmin < 1e-13 * dmax:
        return 2, Rk, keepnode, keepsym, A, tau, S, sw, g, h, cond
    if need_cond:
        Rf = np.zeros((M, M))
        for i in range(M):
            for c in range(i, M):
                Rf[i, c] = A[c, i]
        if need_cond == 2:
            # only the test cond G > cond_thr is needed: decide it with the Frobenius bounds
            # kF / M <= cond_2(R) <= kF, kF = |R|_F |R^-1|_F, when they settle it (margin 1e-6)
            Ri = np.zeros((M, M))
            for c in range(M):                     # columns of R^-1, back substitution
                Ri[c, c] = 1.0 / Rf[c, c]
                for i in range(c - 1, -1, -1):
                    s = 0.0
                    for k in range(i + 1, c + 1):
                        s += Rf[i, k] * Ri[k, c]
                    Ri[i, c] = -s / Rf[i, i]
            kF = math.sqrt(np.sum(Rf * Rf) * np.sum(Ri * Ri))
            if kF * kF < cond_thr * (1 - 1e-6):
                return 0, Rk, keepnode, keepsym, A, tau, S, sw, g, h, kF * kF      # upper bound
            if (kF / M) ** 2 > cond_thr * (1 + 1e-6):
                return 0, Rk, keepnode, keepsym, A, tau, S, sw, g, h, (kF / M) ** 2  # lower bound
        sv = np.linalg.svd(Rf)[1]                  # numba's LAPACK gesdd binding (cacheable)
        cond = (sv[0] / sv[-1]) ** 2
    return 0, Rk, keepnode, keepsym, A, tau, S, sw, g, h, cond


@njit(cache=True)
def _solve_rt(qr, M, b, out):
    """out = R^-T b (forward substitution with R^T; qr is the transposed factorisation)."""
    for i in range(M):
        s = b[i]
        for k in range(i):
            s -= qr[i, k] * out[k]
        out[i] = s / qr[i, i]


@njit(cache=True)
def _batch(P, nodes, symcodes, symorder, exps, alpha, delta, cutoff, tensor, adapt, a_rows,
           a_cond, a_grow, a_max, lo, hi, cs, gx0, gy0, nx, ny, cstart, cnode, want,
           ptr, kidx, vals, start, stats, status, exact_cond):
    """Rows at points P[start:], written to kidx/vals from ptr[start]; stops when the buffer
    is full.  Returns the index of the first unprocessed point."""
    M = exps.shape[0]
    K = symcodes.shape[0]
    cap = kidx.shape[0]
    i0 = ek0 = ek1 = e20 = e02 = 0
    for c in range(M):
        e0, e1 = exps[c, 0], exps[c, 1]
        if e0 == 0 and e1 == 0:
            i0 = c
        elif e0 == 1 and e1 == 0:
            ek0 = c
        elif e0 == 0 and e1 == 1:
            ek1 = c
        elif e0 == 2 and e1 == 0:
            e20 = c
        elif e0 == 0 and e1 == 2:
            e02 = c
    ek = (ek0, ek1)
    e2k = (e20, e02)
    B = delta * (a_max * a_grow if adapt else 1.0) * 1.0001
    # 0: no condition number; 1: exact (SVD); 2: only the adapt test (bounds, SVD if unclear)
    need_cond = 1 if exact_cond else (2 if adapt else 0)
    scale = np.empty(K)
    for s in range(K):
        scale[s] = delta ** float(symorder[s])
    tiny = 1e-14 * max(1.0, max(nodes[:, 0].max() - nodes[:, 0].min(),
                               nodes[:, 1].max() - nodes[:, 1].min()))
    n = P.shape[0]
    for p in range(start, n):
        x = P[p]
        # candidate nodes: cells overlapping the box x +- B, sorted by node index
        ix0 = max(0, int(math.floor((x[0] - B - gx0) / cs)))
        ix1 = min(nx - 1, int(math.floor((x[0] + B - gx0) / cs)))
        iy0 = max(0, int(math.floor((x[1] - B - gy0) / cs)))
        iy1 = min(ny - 1, int(math.floor((x[1] + B - gy0) / cs)))
        cnt = 0
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                c = ix * ny + iy
                cnt += cstart[c + 1] - cstart[c]
        cand = np.empty(cnt, dtype=np.int64)
        q = 0
        bad = False
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                c = ix * ny + iy
                for t in range(cstart[c], cstart[c + 1]):
                    j = cnode[t]
                    d0 = x[0] - nodes[j, 0]
                    d1 = x[1] - nodes[j, 1]
                    if abs(d0) < B and abs(d1) < B:
                        if d0 * d0 + d1 * d1 < tiny * tiny:
                            bad = True
                        cand[q] = j
                        q += 1
        cand = np.sort(cand[:q])
        if bad:
            status[p] = 4
            return p
        dw0, dw1 = delta, delta
        st, Rk, kn, ks, qr, tau, S, sw, g, h, cond = _fit(
            x, cand, nodes, symcodes, exps, alpha, delta, cutoff, tensor, dw0, dw1, need_cond,
            a_cond)
        if adapt:
            while ((st != 0 or Rk < a_rows * M or cond > a_cond)
                   and max(dw0, dw1) < a_max * delta):
                if tensor:
                    c0 = (x[0] - dw0 < lo) or (x[0] + dw0 > hi)
                    c1 = (x[1] - dw1 < lo) or (x[1] + dw1 > hi)
                    if not c0 and not c1:
                        c0 = True
                        c1 = True
                    if c0:
                        dw0 = dw0 * a_grow
                    if c1:
                        dw1 = dw1 * a_grow
                else:
                    dw0 = dw0 * a_grow
                    dw1 = dw1 * a_grow
                st, Rk, kn, ks, qr, tau, S, sw, g, h, cond = _fit(
                    x, cand, nodes, symcodes, exps, alpha, delta, cutoff, tensor, dw0, dw1,
                    need_cond, a_cond)
        if st != 0:
            status[p] = st
            return p
        base = ptr[p]
        if base + Rk > cap:
            return p
        stats[p, 0] = cond
        stats[p, 1] = Rk
        stats[p, 2] = dw0
        stats[p, 3] = dw1
        # Q1 y = Q (y; 0) and Q1^T v = (Q^T v)[:M], with the reflectors (Q1 never formed)
        e = np.zeros(M)
        a = np.empty(M)
        tmp = np.empty(Rk)
        tmp2 = np.empty(Rk)
        out = np.empty(Rk)
        col = np.empty(Rk)

        def a_of(j):
            for c in range(M):
                e[c] = 0.0
            e[j] = S[j]
            _solve_rt(qr, M, e, a)
            y = np.zeros(Rk)
            y[:M] = a
            _apply_q(qr, tau, M, y)
            return y                                        # Q1 a

        def q1q1t(v):
            y = v.copy()
            _apply_qt(qr, tau, M, y)
            y[M:] = 0.0
            _apply_q(qr, tau, M, y)
            return y

        for r in range(Rk):
            kidx[base + r] = kn[r] * K + ks[r]
        # u
        if want[0]:
            q0 = a_of(i0)
            for r in range(Rk):
                vals[0, base + r] = q0[r] * sw[r] * scale[ks[r]]
        for k in range(2):
            if want[1 + k]:
                qe = a_of(ek[k])
                q0 = a_of(i0)
                for r in range(Rk):
                    tmp[r] = g[r, k] * q0[r]
                _proj2(qr, tau, M, tmp, out)
                for r in range(Rk):
                    vals[1 + k, base + r] = (qe[r] * sw[r] / delta + out[r] * sw[r]) * scale[ks[r]]
        if want[3]:
            q = a_of(i0)
            rowv = np.zeros(Rk)
            for k in range(2):
                qb = a_of(e2k[k])
                for r in range(Rk):
                    rowv[r] += 2 * qb[r] * sw[r] / delta ** 2
                qe = a_of(ek[k])
                for r in range(Rk):
                    tmp[r] = g[r, k] * qe[r]
                _proj2(qr, tau, M, tmp, out)
                for r in range(Rk):
                    rowv[r] += 2 * out[r] * sw[r] / delta
                for r in range(Rk):
                    tmp[r] = g[r, k] * q[r]
                inner = q1q1t(tmp)
                for r in range(Rk):
                    tmp[r] = h[r, k] * q[r]
                _proj2(qr, tau, M, tmp, out)
                for r in range(Rk):
                    tmp2[r] = g[r, k] * inner[r]
                _proj2(qr, tau, M, tmp2, col)
                for r in range(Rk):
                    rowv[r] += (out[r] - 2 * col[r]) * sw[r]
            for r in range(Rk):
                vals[3, base + r] = rowv[r] * scale[ks[r]]
        ptr[p + 1] = base + Rk
    return n


# ----------------------------------------------------------------------------- wrapper
class RowEval2DNumba:
    """Batch row evaluator, same parameters as `rows2d.RowEval2D` (bump weights only)."""

    def __init__(self, op, stats=None, weight="bump", adapt=None):
        if weight not in ("bump", "bump-tensor"):
            raise ValueError("the compiled evaluator supports the bump weights only")
        self.op, self.stats, self.weight = op, stats, weight
        self.adapt = None if adapt is None else dict(
            dict(rows=1.5, cond=1e8, grow=1.15, max=4.0, box=(0.0, 1.0)), **adapt)
        self.symcodes = np.array([_SYMCODE[s] for s in op.symbols], dtype=np.int64)
        self.symorder = np.array([{"u": 0, "dx": 1, "dy": 1, "lap": 2}[s] for s in op.symbols],
                                 dtype=np.int64)
        self.exps = np.ascontiguousarray(op.exps, dtype=np.int64)
        nodes = np.ascontiguousarray(op.nodes)
        self.nodes = nodes
        cs = op.delta                               # cell size of the search grid
        self.gx0, self.gy0 = nodes[:, 0].min() - 1e-12, nodes[:, 1].min() - 1e-12
        self.nx = int((nodes[:, 0].max() - self.gx0) // cs) + 1
        self.ny = int((nodes[:, 1].max() - self.gy0) // cs) + 1
        cell = (((nodes[:, 0] - self.gx0) // cs).astype(np.int64) * self.ny
                + ((nodes[:, 1] - self.gy0) // cs).astype(np.int64))
        order = np.argsort(cell, kind="stable")
        self.cnode = order.astype(np.int64)
        self.cstart = np.searchsorted(cell[order], np.arange(self.nx * self.ny + 1)).astype(np.int64)
        self.cs = cs

    def batch(self, P, want=("u", "lap")):
        """Rows at the points P (n, 2): (ptr (n+1,), data-row indices, {name: values}),
        values already multiplied by the row scale, as `RowEval2D.rows`."""
        P = np.ascontiguousarray(P, dtype=float).reshape(-1, 2)
        n = len(P)
        op, ad = self.op, self.adapt
        w = np.array(["u" in want, "dx" in want, "dy" in want, "lap" in want])
        ptr = np.zeros(n + 1, dtype=np.int64)
        cap = max(1024, n * len(op.symbols) * 64)
        kidx = np.empty(cap, dtype=np.int64)
        vals = np.zeros((4, cap))
        stats = np.full((n, 4), np.nan)
        status = np.zeros(n, dtype=np.int64)
        start = 0
        lo, hi = ad["box"] if ad else (0.0, 1.0)
        while True:
            start = _batch(P, self.nodes, self.symcodes, self.symorder, self.exps,
                           float(op.alpha), float(op.delta), float(op.cutoff),
                           self.weight == "bump-tensor", ad is not None,
                           float(ad["rows"]) if ad else 0.0, float(ad["cond"]) if ad else 0.0,
                           float(ad["grow"]) if ad else 1.0, float(ad["max"]) if ad else 1.0,
                           float(lo), float(hi), float(self.cs), float(self.gx0),
                           float(self.gy0), self.nx, self.ny, self.cstart, self.cnode, w,
                           ptr, kidx, vals, start, stats, status, self.stats is not None)
            if start >= n:
                break
            if status[start]:
                why = {1: "fewer local rows than basis functions",
                       2: "local least-squares problem is rank deficient",
                       3: "no node within the support", 4: "evaluation at a node: use the "
                       "nodal data directly"}[int(status[start])]
                raise np.linalg.LinAlgError(why) if status[start] < 4 else ValueError(why)
            cap *= 2                                     # buffer full: grow and resume
            kidx = np.concatenate([kidx, np.empty(cap - len(kidx), dtype=np.int64)])
            vals = np.concatenate([vals, np.zeros((4, cap - vals.shape[1]))], axis=1)
        nnz = ptr[-1]
        if self.stats is not None:
            self.stats.extend((P[i, 0], P[i, 1], stats[i, 0], int(stats[i, 1]), stats[i, 2],
                               stats[i, 3]) for i in range(n))
        names = ("u", "dx", "dy", "lap")
        return ptr, kidx[:nnz], {nm: vals[i, :nnz] for i, nm in enumerate(names) if nm in want}

    def rows(self, x, want=("u", "lap")):
        """Single-point interface of `RowEval2D.rows`."""
        ptr, keep, v = self.batch(np.asarray(x, float)[None, :], want)
        return keep, v
