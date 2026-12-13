"""E32 (certificate) - zero winding of det b by constant-term dominance, in interval arithmetic.

For the bump weight the symbol of the embedded variant (lambda = nu = 0) is a finite Laurent
polynomial in w = e^{i theta}:  S_{k,q}(w) = sum_j Phi_q''(s_k - j) w^j  (q = 0, 1; the ODE-defined
slot is 0 for the homogeneous principal part), and det b = det S(w) / (w - 1)^2, the division being
exact because every collocation row annihilates affine data.  If |c_0| > sum_{k != 0} |c_k| for the
coefficients c_k of det b, then det b has no zero on the circle and winding number 0 (Rouche).

This script certifies that inequality rigorously, independently of E32's FFT:
  * the collocation points are the exact fractions s = i/20; the support test |s - j| < c is done
    in exact rational arithmetic (a node exactly at distance c has weight 0 and is dropped);
  * the shape-function second derivatives Phi_q''(s - j) are recomputed in interval arithmetic
    (mpmath.iv, 60 digits) from the normal-equation form of the same formulas as hbmls.SWIMLS1D:
        B0 = G^-1 A^T W,  B1 = G^-1 A^T W1 (I - A B0),
        B2 = G^-1 [A^T W2 (I - A B0) - 2 A^T W1 A B1],   G = A^T W A,
        u'' = 2 B0[2]/d^2 + 2 B1[1]/d + B2[0]   (columns times d^r),
    with W1 = W w'/w, W2 = W w''/w, and G^-1 applied by interval Gaussian elimination;
  * det S is formed as a Laurent polynomial with interval coefficients, (w - 1)^2 is divided out
    by synthetic division from the top (which encloses the exact quotient), and the remainder is
    checked to contain 0;
  * the certified margin is the lower end of |c_0| - sum_{k != 0} |c_k|.

Pairs: s1 < s2 on the grid i/20, i = 1..19 (171 pairs), embedded variant, m = 4, 5, default bump
supports, as in E32 and E19's index map.  The floating-point Phi'' of hbmls are compared with the
enclosures (max deviation printed).  Run from the repo root:
    python3 -m experiments.e32_interval_certificate
"""
import csv
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv, mp

from swimls_bvp.supports import paper_c
from swimls_bvp.symbol import UnitSymbol

ROOT = Path(__file__).resolve().parents[1]
iv.dps = 60
mp.dps = 60
ALPHA = 4                 # embedded variant: alpha = 4, data orders (0, 1, 2)
ORDERS = (0, 1, 2)


def lo(x):
    return mp.mpf(x._mpi_[0])


def hi(x):
    return mp.mpf(x._mpi_[1])


def down(x, k=18):
    """x rounded down at 10^-k (for printing a lower bound)."""
    return mp.nstr(mp.floor(x * 10**k) / mp.mpf(10)**k, 30)


def up(x, k=18):
    return mp.nstr(mp.ceil(x * 10**k) / mp.mpf(10)**k, 30)


def falling(e, r):
    out = 1
    for t in range(r):
        out *= (e - t)
    return out


def solve(G, B):
    """Interval Gaussian elimination (partial pivoting on midpoints): G X = B."""
    n = len(G)
    G = [row[:] for row in G]
    B = [row[:] for row in B]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(G[i][k].mid))
        G[k], G[p] = G[p], G[k]
        B[k], B[p] = B[p], B[k]
        piv = G[k][k]
        if 0 in piv:
            raise ArithmeticError("pivot interval contains 0")
        for i in range(k + 1, n):
            f = G[i][k] / piv
            G[i] = [G[i][j] - f * G[k][j] for j in range(n)]
            B[i] = [B[i][j] - f * B[k][j] for j in range(len(B[k]))]
    X = [None] * n
    for k in reversed(range(n)):
        X[k] = [(B[k][j] - sum((G[k][i] * X[i][j] for i in range(k + 1, n)), iv.mpf(0))) / G[k][k]
                for j in range(len(B[k]))]
    return X


def matmul(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), iv.mpf(0)) for j in range(len(B[0]))]
            for i in range(len(A))]


def T(M):
    return [list(r) for r in zip(*M)]


def phi2(s, m, c):
    """Interval enclosures of Phi_q''(s - j) for nodes j with |s - j| < c (exact test).
    Returns {(j, q): interval} for q in ORDERS."""
    a = ALPHA
    d = iv.mpf(Fraction(c).numerator) / Fraction(c).denominator
    sf = Fraction(s)
    cf = Fraction(c)
    nodes = [j for j in range(-30, 31) if abs(sf - j) < cf]
    rows = [(j, r) for j in nodes for r in ORDERS]
    x = iv.mpf(sf.numerator) / sf.denominator
    W, g1, g2, A = [], [], [], []
    for (j, r) in rows:
        t = x - j                               # x - x_j
        sv = (t / d) ** 2
        one = 1 - sv
        w = abs(t) ** (-a) * iv.exp(1 - 1 / one)
        g = -a / t - 2 * t / (d ** 2 * one ** 2)
        dg = a / t ** 2 - 2 / (d ** 2 * one ** 2) - 8 * t ** 2 / (d ** 4 * one ** 3)
        W.append(w)
        g1.append(g)
        g2.append(g * g + dg)
        z = (j - x) / d                         # (x_j - x)/delta
        A.append([falling(e, r) * z ** (e - r) if e >= r else iv.mpf(0) for e in range(m + 1)])
    R = len(rows)
    At = T(A)
    AtW = [[At[e][i] * W[i] for i in range(R)] for e in range(m + 1)]
    AtW1 = [[At[e][i] * W[i] * g1[i] for i in range(R)] for e in range(m + 1)]
    AtW2 = [[At[e][i] * W[i] * g2[i] for i in range(R)] for e in range(m + 1)]
    G = matmul(AtW, A)
    B0 = solve(G, AtW)                                    # (M x R)
    AB0 = matmul(A, B0)                                   # (R x R)
    IminAB0 = [[(1 if i == k else 0) - AB0[i][k] for k in range(R)] for i in range(R)]
    B1 = solve(G, matmul(AtW1, IminAB0))
    rhs2a = matmul(AtW2, IminAB0)
    rhs2b = matmul(matmul(AtW1, A), B1)
    B2 = solve(G, [[rhs2a[e][k] - 2 * rhs2b[e][k] for k in range(R)] for e in range(m + 1)])
    out = {}
    for k, (j, r) in enumerate(rows):
        u2 = 2 * B0[2][k] / d ** 2 + 2 * B1[1][k] / d + B2[0][k]
        out[(j, r)] = u2 * d ** r
    return out


def laurent_mul(p, q):
    out = {}
    for i, a in p.items():
        for j, b in q.items():
            out[i + j] = out.get(i + j, iv.mpf(0)) + a * b
    return out


def det_b_coeffs(s1, s2, m, c):
    S = []
    for s in (s1, s2):
        ph = phi2(s, m, c)
        S.append([{j: v for (j, r), v in ph.items() if r == q} for q in (0, 1)])
    p = laurent_mul(S[0][0], S[1][1])
    for k, v in laurent_mul(S[0][1], S[1][0]).items():
        p[k] = p.get(k, iv.mpf(0)) - v
    lo, hi = min(p), max(p)
    # divide sum_{k=lo}^{hi} p_k w^k by (w - 1)^2 = w^2 - 2w + 1, from the top
    coef = [p.get(k, iv.mpf(0)) for k in range(lo, hi + 1)]   # ascending
    num = coef[::-1]                                             # descending
    quot = []
    for i in range(len(num) - 2):
        qv = num[i]
        quot.append(qv)
        num[i + 1] = num[i + 1] + 2 * qv
        num[i + 2] = num[i + 2] - qv
    rem = num[-2:]
    quot = quot[::-1]                                            # ascending, powers lo..hi-2
    return {lo + i: v for i, v in enumerate(quot)}, rem, ph


def float_check(s1, s2, m):
    """Max |Phi''_float - mid(enclosure)| over the table, for the report."""
    us = UnitSymbol("embedded", m, (float(s1), float(s2)), J=25, weight="bump")
    dev = 0.0
    for k, s in enumerate((s1, s2)):
        ph = phi2(s, m, paper_c("embedded", m, "bump"))
        for (j, r), v in ph.items():
            if r > 1:
                continue
            col = list(us.j).index(float(j))
            dev = max(dev, abs(us.tab[2, k, r, col] - float(v.mid)))
    return dev


def main():
    rows = []
    for m in (4, 5):
        c = paper_c("embedded", m, "bump")
        worst = None
        n_ok = 0
        for i1 in range(1, 20):
            for i2 in range(i1 + 1, 20):
                s1, s2 = Fraction(i1, 20), Fraction(i2, 20)
                cb, rem, _ = det_b_coeffs(s1, s2, m, c)
                assert all(0 in r for r in rem), "remainder of the division by (w-1)^2 excludes 0"
                c0 = cb.get(0, iv.mpf(0))
                rest = sum((abs(v) for k, v in cb.items() if k != 0), iv.mpf(0))
                margin = abs(c0) - rest
                ok = bool(lo(margin) > 0)
                n_ok += ok
                rows.append(dict(m=m, s1=float(s1), s2=float(s2), degree_lo=min(cb), degree_hi=max(cb),
                                 margin_lo=down(lo(margin)), margin_hi=up(hi(margin)),
                                 width=mp.nstr(hi(margin) - lo(margin), 3), certified=ok))
                if worst is None or lo(margin) < lo(worst[0]):
                    worst = (margin, s1, s2)
        mg, s1, s2 = worst
        print(f"m={m} (c={c}): {n_ok} of 171 pairs certified (winding 0); smallest margin in "
              f"[{down(lo(mg), 15)}, {up(hi(mg), 15)}] at ({float(s1):.2f}, {float(s2):.2f})")
        print(f"      float Phi'' vs enclosure midpoints at that pair: max deviation "
              f"{float_check(s1, s2, m):.1e}; widest margin enclosure over all pairs "
              f"{max(float(r['width']) for r in rows if r['m'] == m):.1e}")
    ties = {}
    for r in rows:
        ties.setdefault(r["m"], []).append(r)
    for m, rr in ties.items():
        mn = min(Fraction(x["margin_lo"]) for x in rr)
        at = [(x["s1"], x["s2"]) for x in rr if abs(Fraction(x["margin_lo"]) - mn) < Fraction(1, 10**12)]
        print(f"m={m}: pairs attaining the smallest margin (to 1e-12): {at}")
    with open(ROOT / "results" / "e32_interval_certificate.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
