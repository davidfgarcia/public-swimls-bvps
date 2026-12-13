"""High-precision (mpmath) reference for SWIMLS1D: u, u', u'' at a point, for checking
float64 results near the nodes, where cancellation limits the float evaluator."""
import mpmath as mp
import numpy as np


def _logweight(tt, a, d, weight):
    """log W, W'/W and W''/W at offset tt for the Gaussian-damped or bump weight;
    None outside the bump's support."""
    if weight == "bump":
        u = tt / d
        if abs(u) >= 1:
            return None
        q = 1 - u * u
        lw = -a * mp.log(abs(tt)) + 1 - 1 / q
        g1 = -a / tt - 2 * u / (q * q) / d
        g2 = g1 * g1 + a / tt**2 - (2 + 6 * u * u) / (q**3 * d * d)
        return lw, g1, g2
    lw = -a * mp.log(abs(tt)) - (tt / d) ** 2
    g1 = -a / tt - 2 * tt / d**2
    return lw, g1, g1 * g1 + a / tt**2 - 2 / d**2


def evaluate_mp(op, x, data, dps=60):
    """(u, u', u'') of the SWIMLS1D operator `op` at x for nodal data `data`, as floats."""
    with mp.workdps(dps):
        x = mp.mpf(x)
        a, d = op.alpha, mp.mpf(op.delta)
        nodes = [mp.mpf(v) for v in op.nodes]
        M = op.degree + 1
        weight = getattr(op, "weight", "gauss")
        lwg = [(j, _logweight(x - nodes[op.row_node[j]], a, d, weight)) for j in range(op.R)]
        lwg = [(j, v) for j, v in lwg if v is not None]
        rows = [j for j, _ in lwg]
        R = len(rows)
        lw = [v[0] for _, v in lwg]
        g1 = [v[1] for _, v in lwg]
        g2 = [v[2] for _, v in lwg]
        mx = max(lw)
        W = [mp.e ** (l - mx) for l in lw]
        A = mp.matrix(R, M)
        for k, j in enumerate(rows):
            r = int(op.row_order[j])
            z = (nodes[op.row_node[j]] - x) / d
            for e in range(r, M):
                A[k, e] = mp.ff(e, r) * z ** (e - r)
        # data scaled like the rows (delta^r)
        y = mp.matrix([mp.mpf(float(data[j])) * d ** int(op.row_order[j]) for j in rows])
        WA = mp.matrix(R, M)
        for j in range(R):
            for e in range(M):
                WA[j, e] = W[j] * A[j, e]
        G = A.T * WA
        solve = lambda rhs: mp.lu_solve(G, rhs)
        b0 = solve(WA.T * y)
        res = y - A * b0
        b1 = solve(WA.T * mp.matrix([g1[j] * res[j] for j in range(R)]))
        Ab1 = A * b1
        b2 = solve(WA.T * mp.matrix([g2[j] * res[j] - 2 * g1[j] * Ab1[j] for j in range(R)]))
        u0 = b0[0]
        u1 = b0[1] / d + b1[0]
        u2 = 2 * b0[2] / d**2 + 2 * b1[1] / d + b2[0]
        return float(u0), float(u1), float(u2)


def phi_mp_values(op, x, dps=40):
    """(phi, phi', phi'') of `op` at x in `dps`-digit arithmetic, as a list of
    (row index, (mpf, mpf, mpf)) for the rows kept by the cutoff.  Same rows as the float
    evaluator; normal equations are safe at this precision."""
    with mp.workdps(dps):
        w, _, _ = op._weights(float(x))                    # only to select the rows
        lev = (1.0 + np.abs(x - op.nodes) / op.delta) ** (2 * op.degree)
        rows = np.nonzero((w * lev > op.cutoff)[op.row_node])[0]
        X = mp.mpf(x)
        a, d = op.alpha, mp.mpf(op.delta)
        M = op.degree + 1
        R = len(rows)
        weight = getattr(op, "weight", "gauss")
        t = [X - mp.mpf(op.nodes[op.row_node[j]]) for j in rows]
        lwg = [_logweight(tt, a, d, weight) for tt in t]
        keep = [k for k, v in enumerate(lwg) if v is not None]
        rows, t, lwg = [rows[k] for k in keep], [t[k] for k in keep], [lwg[k] for k in keep]
        R = len(rows)
        lw = [v[0] for v in lwg]
        g1 = [v[1] for v in lwg]
        g2 = [v[2] for v in lwg]
        mx = max(lw)
        W = [mp.e ** (l - mx) for l in lw]
        A = mp.matrix(R, M)
        for k, j in enumerate(rows):
            r = int(op.row_order[j])
            z = -t[k] / d
            for e in range(r, M):
                A[k, e] = mp.ff(e, r) * z ** (e - r)
        AtW = mp.matrix(M, R)
        for k in range(R):
            for e in range(M):
                AtW[e, k] = A[k, e] * W[k]
        Gi = mp.inverse(AtW * A)
        B0 = Gi * AtW                                         # M x R
        B0g1, B0g2 = mp.matrix(M, R), mp.matrix(M, R)
        for e in range(M):
            for k in range(R):
                B0g1[e, k] = B0[e, k] * g1[k]
                B0g2[e, k] = B0[e, k] * g2[k]
        B1 = B0g1 - (B0g1 * A) * B0
        B2 = B0g2 - (B0g2 * A) * B0 - 2 * ((B0g1 * A) * B1)
        vals = []
        for k, j in enumerate(rows):
            sc = d ** int(op.row_order[j])
            u0 = B0[0, k]
            u1 = B0[1, k] / d + B1[0, k]
            u2 = 2 * B0[2, k] / d**2 + 2 * B1[1, k] / d + B2[0, k]
            vals.append((j, (u0 * sc, u1 * sc, u2 * sc)))
        return vals


def phi_mp(op, x, dps=40):
    """(phi, phi', phi'') of `op` at x computed in `dps`-digit arithmetic, returned as
    float64 arrays (see phi_mp_values for the unrounded values)."""
    out = [np.zeros(op.R) for _ in range(3)]
    for j, v in phi_mp_values(op, x, dps):
        for k in range(3):
            out[k][j] = float(v[k])
    return tuple(out)
