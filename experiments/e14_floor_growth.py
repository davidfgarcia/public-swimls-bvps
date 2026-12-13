"""E14 - what makes SWIMLS errors grow past the precision floor?

Model: each collocation row is a sum of many entries of size ~h^-2 that cancel almost
completely on smooth data.  Rounding of the stored entries leaves a residual ~eps h^-2
that the O(1) Green's function turns into an O(eps h^-2) error.  Cubic OSC escapes because
its entries come in exact negative pairs (the cancellation survives rounding).

(A) Random relative noise eta added to the entries of OSC and SWIMLS matrices.
(B) SWIMLS with the 40-digit shape functions kept in long double through the solve
    (float64 LU + iterative refinement with long-double residuals), against the same
    entries stored in float64 and against the plain float64 evaluator.

Run from the repo root:  python3 -m experiments.e14_floor_growth [quick]
"""
import csv
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np

from swimls_bvp.supports import DEFAULT_WEIGHT, paper_c
from swimls_bvp.bvp import _bc_rows, _hermite_cubic, collocation_points, solve_osc, solve_swimls
from swimls_bvp.problems import problem_robin
from swimls_bvp.swimls1d import SWIMLS1D

ROOT = Path(__file__).resolve().parents[1]


def phi_ld(op, x, dps=40):
    """40-digit (phi, phi', phi'') of op at x returned as long doubles (no float64 rounding)."""
    from swimls_bvp import mpref
    with mp.workdps(dps):
        vals = mpref.phi_mp_values(op, x, dps)
    out = [np.zeros(op.R, dtype=np.longdouble) for _ in range(3)]
    for j, v in vals:
        for k in range(3):
            out[k][j] = np.longdouble(mp.nstr(v[k], 30))
    return out


def osc_system(P, x):
    n = len(x)
    xs = collocation_points(x, 2, "gauss")
    L = np.zeros((len(xs), 2 * n))
    for k, t in enumerate(xs):
        i = min(np.searchsorted(x, t) - 1, n - 2)
        hk = x[i + 1] - x[i]
        H, H1, H2 = _hermite_cubic((t - x[i]) / hk, hk)
        L[k, [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]] = P.p(t) * H2 + P.q(t) * H1 + P.r(t) * H
    C, d = _bc_rows(P, n)
    return np.vstack([C, L]), np.concatenate([d, [P.f(t) for t in xs]])


def swimls_ld(P, x, mode, m, alpha):
    """Assemble with long-double 40-digit shape functions; return (float64-stored error,
    long-double refined error)."""
    n = len(x)
    h = x[1] - x[0]
    orders = (0, 1, 2) if mode == "embedded" else (0, 1)
    op = SWIMLS1D(x, orders, m, alpha, paper_c(mode, m) * h, weight=DEFAULT_WEIGHT)
    T = np.zeros((op.R, 2 * n), dtype=np.longdouble)
    g = np.zeros(op.R, dtype=np.longdouble)
    for i, xi in enumerate(x):
        T[op.index(i, 0), 2 * i] = 1
        T[op.index(i, 1), 2 * i + 1] = 1
        if mode == "embedded":
            T[op.index(i, 2), 2 * i] = -np.longdouble(P.r(xi)) / np.longdouble(P.p(xi))
            T[op.index(i, 2), 2 * i + 1] = -np.longdouble(P.q(xi)) / np.longdouble(P.p(xi))
            g[op.index(i, 2)] = np.longdouble(P.f(xi)) / np.longdouble(P.p(xi))
    xs = collocation_points(x, 2, "gauss")
    Lphi = np.zeros((len(xs), op.R), dtype=np.longdouble)
    for k, t in enumerate(xs):
        p0, p1, p2 = phi_ld(op, t)
        Lphi[k] = np.longdouble(P.p(t)) * p2 + np.longdouble(P.q(t)) * p1 + np.longdouble(P.r(t)) * p0
    C, d = _bc_rows(P, n)
    K = np.vstack([C.astype(np.longdouble), Lphi @ T])
    b = np.concatenate([d.astype(np.longdouble),
                        np.array([P.f(t) for t in xs], dtype=np.longdouble) - Lphi @ g])
    K64 = K.astype(np.float64)
    z = np.linalg.solve(K64, b.astype(np.float64))
    Y = P.exact(x)[0]
    e64 = np.max(np.abs(z[0::2] - Y))
    for _ in range(4):
        r = (b - K @ z.astype(np.longdouble)).astype(np.float64)
        z = z + np.linalg.solve(K64, r)
    return e64, np.max(np.abs(z[0::2] - Y))


def main(quick=False):
    P = problem_robin()
    rows = []
    rng = np.random.default_rng(0)
    print("(A) random relative noise eta on the matrix entries (median of 3)")
    for name in ("osc", "hermite m=6", "embedded m=6"):
        parts = []
        for n in (257, 513, 1025):
            x = np.linspace(0, 1, n)
            Y = P.exact(x)[0]
            if name == "osc":
                K, b = osc_system(P, x)
            else:
                mode = name.split()[0]
                sol = solve_swimls(P, x, mode, 6, 2 if mode == "hermite" else 4, None)
                K, b = sol.matrix, sol.rhs
            base = np.max(np.abs(np.linalg.solve(K, b)[0::2] - Y))
            res = {"0": base}
            for eta in (1e-15, 1e-13):
                errs = [np.max(np.abs(np.linalg.solve(
                    K * (1 + eta * rng.standard_normal(K.shape) * (K != 0)), b)[0::2] - Y))
                    for _ in range(3)]
                res[f"{eta:g}"] = float(np.median(errs))
            rows.append(dict(part="A", method=name, n=n, err_base=res["0"],
                             err_eta_1e15=res["1e-15"], err_eta_1e13=res["1e-13"]))
            parts.append(f"n={n}: {res['0']:.1e} / {res['1e-15']:.1e} / {res['1e-13']:.1e}")
        print(f"  {name:13s} (none / 1e-15 / 1e-13)  " + " | ".join(parts), flush=True)

    print("(B) float64 evaluator vs 40-digit entries stored in float64 vs kept in long double")
    cases = [("hermite", 6, 2, (257, 513) if quick else (257, 513, 1025)),
             ("embedded", 6, 4, (257, 513))]
    for mode, m, alpha, ns in cases:
        for n in ns:
            t0 = time.time()
            x = np.linspace(0, 1, n)
            sol = solve_swimls(P, x, mode, m, alpha, None)
            ef = np.max(np.abs(sol.y - P.exact(x)[0]))
            e64, eld = swimls_ld(P, x, mode, m, alpha)
            rows.append(dict(part="B", method=f"{mode} m={m}", n=n, err_float64=ef,
                             err_mp_stored_float64=e64, err_mp_longdouble=eld))
            print(f"  {mode:8s} m={m} n={n:5d}: float64 {ef:.2e} | 40-digit stored float64 {e64:.2e} | "
                  f"40-digit long double {eld:.2e}   ({time.time() - t0:.0f}s)", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "e14_floor_growth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(quick="quick" in sys.argv)
