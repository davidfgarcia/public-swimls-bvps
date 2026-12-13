"""E25 - one-step deferred correction with the parity theorem's leading term.

The nodal error is e = y_h - y = -h^(m-1) beta v + O(h^m), where L v = p y^(m+1)/(m+1)! with
homogeneous boundary conditions and beta is a unit-grid constant (E8).  One correction step:
  1. solve for y_h;
  2. estimate y^(m+1) at the nodes from the computed nodal data (a local least-squares fit of
     degree m + 3 to y_i and y'_i on the nearest 2*floor((m+3)/2) + 5 nodes, differentiated m + 1 times);
  3. solve L v_h = p g with homogeneous boundary conditions with the same matrix (a second
     right-hand side), g the estimate of y^(m+1)/(m+1)! interpolated between nodes;
  4. y_c = y_h + h^(m-1) beta v_h.
Expected: order m - 1 -> m for odd m at symmetric points and for asymmetric points.

Robin problem (variable coefficients), bump weight, paper supports.  Writes
results/e25_deferred_correction.{csv,log}.  Run:  python3 -m experiments.e25_deferred_correction
"""
import csv
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from experiments.e8_parity_proof_checks import beta_c
from swimls_bvp.bvp import BVP, solve_swimls
from swimls_bvp.problems import problem_robin

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
GAUSS = (0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3))
ALPHA = {"hermite": 2, "embedded": 4}


def derivative_estimate(x, y, dy, k, deg):
    """k-th derivative at the nodes from a local LS fit of degree deg to (y_i, y'_i)."""
    n = len(x)
    w = deg // 2 + 2                       # nodes on each side (y and y' give 2 data per node)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - w), min(n, i + w + 1)
        if b - a < 2 * w + 1:              # shift the stencil at the ends
            a, b = (0, 2 * w + 1) if a == 0 else (n - 2 * w - 1, n)
        t = x[a:b] - x[i]
        h = x[1] - x[0]
        s = t / h
        e = np.arange(deg + 1)
        V0 = s[:, None] ** e[None, :]
        V1 = np.where(e[None, :] > 0, e[None, :] * s[:, None] ** np.maximum(e[None, :] - 1, 0), 0.0)
        A = np.vstack([V0, V1])
        rhs = np.r_[y[a:b], dy[a:b] * h]
        coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        out[i] = coef[k] * math.factorial(k) / h ** k
    return out


def corrected(P, x, mode, m, pts):
    h = x[1] - x[0]
    sol = solve_swimls(P, x, mode, m, ALPHA[mode], kind=pts)
    beta = beta_c(mode, m, pts)[0]
    g = derivative_estimate(x, sol.y, sol.dy, m + 1, m + 3) / math.factorial(m + 1)
    gs = CubicSpline(x, g)
    Q = BVP(P.p, P.q, P.r, lambda t: float(P.p(t) * gs(t)), P.a, P.b,
            (P.bc_a[0], P.bc_a[1], 0.0), (P.bc_b[0], P.bc_b[1], 0.0))
    v = solve_swimls(Q, x, mode, m, ALPHA[mode], kind=pts)
    return sol.y, sol.y + h ** (m - 1) * beta * v.y, beta


def main():
    P = problem_robin()
    rows = []
    ns = (17, 33, 65, 129, 257)
    cases = [("hermite", 3, "Gauss", GAUSS), ("hermite", 3, "(1/3,2/3)", (1 / 3, 2 / 3)),
             ("embedded", 3, "Gauss", GAUSS), ("hermite", 5, "Gauss", GAUSS),
             ("embedded", 5, "Gauss", GAUSS), ("hermite", 4, "(0.15,0.55)", (0.15, 0.55)),
             ("embedded", 4, "(0.15,0.55)", (0.15, 0.55)), ("embedded", 6, "(0.15,0.55)", (0.15, 0.55))]
    print("nodal error before -> after one correction step (order); Robin problem, bump weight")
    for mode, m, label, pts in cases:
        e0s, e1s = [], []
        for n in ns:
            x = np.linspace(0, 1, n)
            y0, y1, beta = corrected(P, x, mode, m, pts)
            ex = P.exact(x)[0]
            e0s.append(np.max(np.abs(y0 - ex)))
            e1s.append(np.max(np.abs(y1 - ex)))
            rows.append(dict(mode=mode, m=m, points=label, n=n, beta=beta, err_before=e0s[-1],
                             err_after=e1s[-1]))
        o0 = [math.log2(e0s[i] / e0s[i + 1]) for i in range(len(ns) - 1)]
        o1 = [math.log2(e1s[i] / e1s[i + 1]) for i in range(len(ns) - 1)]
        print(f"  {mode:8s} m={m} {label:12s} beta={beta:+.3f}")
        print("     before " + " ".join(f"{e:.1e}" for e in e0s) + " | " + " ".join(f"{o:4.1f}" for o in o0))
        print("     after  " + " ".join(f"{e:.1e}" for e in e1s) + " | " + " ".join(f"{o:4.1f}" for o in o1),
              flush=True)
    with open(ROOT / "results" / "e25_deferred_correction.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
