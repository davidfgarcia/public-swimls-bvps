"""Row-mode evaluation of the 2-D SWIMLS operator: only the rows a solver needs.

`swimls_bvp.swimls2d.SWIMLS2D.phi` forms the full operators B0, B_k, B_kl (data -> local
coefficients), which costs O(R^2 M) per point (R local rows, M basis size).  A collocation
row needs only a few fixed linear combinations of them: the value u(x), the gradient and the
Laplacian.  Every such combination is a row vector of the form

    c^T B0  = ((Q1 a) * sw)^T,                              a = R^-T (S * c)
    c^T B_k = (P (g_k * Q1 a) * sw)^T                       P = Q2 Q2^T
    c^T B_kl (B_kl second-derivative operator)
            = (P (h_kl * Q1 a) * sw)^T - (P (g_l * Q1 a2) * sw)^T - (P (g_k * Q1 a3) * sw)^T,
              a2 = R^-T R^T Q1^T (g_k * Q1 a),   a3 = R^-T R^T Q1^T (g_l * Q1 a)
              (the R^-T R^T cancel: a2 = Q1^T (g_k * Q1 a), a3 = Q1^T (g_l * Q1 a))

(notation of swimls2d: W^1/2 A = Q1 R, complement Q2, column equilibration S, sw = W^1/2,
g_k = d_k log w, h_kl = W_kl / W).  P y is computed as Q (0 ; I) Q^T y with the Householder
reflectors of the same QR factorisation (LAPACK ?ormqr on a vector), so there is no
subtraction of nearly equal terms and each row costs O(R M).  The
factorisation itself is O(R M^2).  Results agree with SWIMLS2D.phi to rounding
(tests/test_sparse2d.py).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lapack, solve_triangular


class RowEval2D:
    """Value, gradient and Laplacian rows of a SWIMLS2D operator at single points."""

    def __init__(self, op, stats=None, weight="gauss", adapt=None):
        """weight: "gauss" (op's |x - x_j|^-alpha exp(-r^2/delta^2)), "bump" (circular,
        |x - x_j|^-alpha psi(r^2/delta^2)) or "bump-tensor" (|x - x_j|^-alpha
        psi(dx^2/delta_x^2) psi(dy^2/delta_y^2)), psi(s) = exp(1 - 1/(1 - s)) for s < 1, else 0,
        as in hbmls; for the bumps delta = op.delta is the support radius (half-width).

        adapt (bumps only): None, or a dict enabling the boundary rule - each evaluation point
        starts from delta = op.delta and, while its local fit has fewer than
        `rows` x dim P_m rows (default 1.5), is rank deficient, or has cond G > `cond`
        (default 1e8), its support is enlarged by the factor `grow` (default 1.15), up to
        `max` x op.delta (default 4): the radius for the circular bump; for the tensor bump
        only the half-widths along axes in which the support crosses the boundary of the
        square `box` (default the unit square), or both if none does.  Each point keeps its
        own support for all its rows (value, gradient, Laplacian), so every row is still exact
        on P_m.  The basis scale stays op.delta."""
        if weight not in ("gauss", "bump", "bump-tensor"):
            raise ValueError("weight must be 'gauss', 'bump' or 'bump-tensor'")
        if adapt is not None and weight == "gauss":
            raise ValueError("the adaptive support rule needs a bump weight")
        self.weight = weight
        self.op = op
        self.stats = stats   # list: (x, y, cond G, local rows, delta_x, delta_y) per point
        self.adapt = None if adapt is None else dict(
            dict(rows=1.5, cond=1e8, grow=1.15, max=4.0, box=(0.0, 1.0)), **adapt)
        e = op.idx
        self.i0 = e[(0, 0)]
        self.ek = (e[(1, 0)], e[(0, 1)])
        self.e2k = (e[(2, 0)], e[(0, 2)])

    def _weights(self, t, r2, dw):
        """Normalised weights, kept data rows, g = grad log w, d_kk log w (k = 0, 1)."""
        op = self.op
        a, d = op.alpha, op.delta
        if self.weight == "gauss":
            lw = -0.5 * a * np.log(r2) - r2 / d ** 2
            inside = np.ones(len(r2), dtype=bool)
        else:
            u = r2[:, None] / dw[0] ** 2 if self.weight == "bump" else t * t / dw[None, :] ** 2
            inside = np.all(u < 1.0, axis=1)
            L = 1.0 - 1.0 / np.maximum(1.0 - u, 1e-300)            # log psi
            lw = np.where(inside, -0.5 * a * np.log(r2) + L.sum(axis=1), -np.inf)
        lw -= lw[inside].max()
        w = np.exp(lw)
        if self.weight == "gauss":
            lev = (1.0 + np.sqrt(r2) / d) ** (2 * op.degree)
            keep = np.nonzero((w * lev > op.cutoff)[op.row_node])[0]
        else:
            keep = np.nonzero((inside & (w > op.cutoff))[op.row_node])[0]
        nd = op.row_node[keep]
        tk, r2k = t[nd], r2[nd]
        # g = grad log w, h_kk = (d_kk w) / w = g_k^2 + d_kk log w
        g = -a * tk / r2k[:, None]
        dkk = [-a * (1.0 / r2k - 2 * tk[:, k] ** 2 / r2k ** 2) for k in range(2)]
        if self.weight == "gauss":
            g = g - 2 * tk / d ** 2
            dkk = [x - 2 / d ** 2 for x in dkk]
        elif self.weight == "bump":
            e = dw[0]
            om = 1.0 - r2k / e ** 2
            L1, L2 = -1.0 / om ** 2, -2.0 / om ** 3                  # L'(u), L''(u)
            g = g + (L1 * 2 / e ** 2)[:, None] * tk
            dkk = [x + L2 * (2 * tk[:, k] / e ** 2) ** 2 + L1 * 2 / e ** 2
                   for k, x in enumerate(dkk)]
        else:
            e2 = dw[None, :] ** 2
            om = 1.0 - tk * tk / e2
            L1, L2 = -1.0 / om ** 2, -2.0 / om ** 3
            g = g + L1 * 2 * tk / e2
            dkk = [x + L2[:, k] * (2 * tk[:, k] / e2[0, k]) ** 2 + L1[:, k] * 2 / e2[0, k]
                   for k, x in enumerate(dkk)]
        return keep, w[nd], g, dkk

    def _fit(self, x, t, r2, dw, need_cond):
        """Local weighted QR at x with weight half-widths dw; (fit dict, failure reason)."""
        op = self.op
        keep, W, g, dkk = self._weights(t, r2, dw)
        h = [g[:, k] * g[:, k] + dkk[k] for k in range(2)]        # h_kk only (Laplacian)
        A = op._rows(-t[op.row_node[keep]] / op.delta, op.row_sym[keep])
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
        if np.min(np.abs(np.diag(Rf))) < 1e-13 * np.max(np.abs(np.diag(Rf))):
            return fit, "local least-squares problem is rank deficient"
        if need_cond:        # local Gram matrix G = A^T W A = Rf^T Rf (columns equilibrated)
            sv = np.linalg.svd(Rf, compute_uv=False)
            fit["cond"] = (sv[0] / sv[-1]) ** 2
        return fit, None

    def _local(self, x):
        op = self.op
        x = np.asarray(x, dtype=float)
        t = x[None, :] - op.nodes
        r2 = np.sum(t * t, axis=1)
        if np.any(r2 < (1e-14 * max(1.0, np.ptp(op.nodes))) ** 2):
            raise ValueError("evaluation at a node: use the nodal data directly")
        dw = np.array([op.delta, op.delta])
        ad = self.adapt
        fit, why = self._fit(x, t, r2, dw, ad is not None or self.stats is not None)
        if ad is not None:
            lo, hi = ad["box"]
            while (why is not None or fit["Rk"] < ad["rows"] * fit["M"]
                   or fit["cond"] > ad["cond"]) and dw.max() < ad["max"] * op.delta:
                if self.weight == "bump-tensor":
                    cross = (x - dw < lo) | (x + dw > hi)      # support crosses the boundary
                    if not cross.any():
                        cross[:] = True
                    dw = np.where(cross, dw * ad["grow"], dw)
                else:
                    dw = dw * ad["grow"]
                fit, why = self._fit(x, t, r2, dw, True)
        if why is not None:
            raise np.linalg.LinAlgError(why)
        if self.stats is not None:
            self.stats.append((x[0], x[1], fit["cond"], fit["Rk"], dw[0], dw[1]))
        qr, tau, Rk, M = fit["qr"], fit["tau"], fit["Rk"], fit["M"]
        Q1, _, _ = lapack.dorgqr(qr[:, :M].copy(), tau)
        lwork = 64 * max(1, Rk)

        def P(y):                                                 # Q2 Q2^T y via reflectors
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
        """{name: row over the local data rows} and the global indices of those rows.
        names: "u", "dx", "dy", "lap"."""
        L = self._local(x)
        Q1, P, sw, S, Rf, g, d = L["Q1"], L["P"], L["sw"], L["S"], L["Rf"], L["g"], L["d"]
        M = Q1.shape[1]

        def a_of(j):                                  # R^-T (S * e_j)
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
        for k, name in enumerate(("dx", "dy")):
            if name in want:
                out[name] = b0(self.ek[k]) / d + bk(k, self.i0)
        if "lap" in want:
            a = a_of(self.i0)
            q = Q1 @ a
            row = np.zeros_like(sw)
            for k in range(2):
                row += 2 * b0(self.e2k[k]) / d ** 2 + 2 * bk(k, self.ek[k]) / d
                # B_kk[i0] = P(h_kk q) sw - 2 P(g_k Q1 Q1^T (g_k q)) sw
                inner = Q1 @ (Q1.T @ (g[:, k] * q))
                row += (P(L["h"][k] * q) - 2 * P(g[:, k] * inner)) * sw
            out["lap"] = row
        return L["keep"], {k: v * L["scale"] for k, v in out.items()}
