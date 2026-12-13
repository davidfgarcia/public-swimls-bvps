"""E2 - does the embedded scheme satisfy the ODE at the nodes?

For the embedded scheme the nodal data include y''_i = (f_i - q_i y'_i - r_i y_i)/p_i.
The exactness rule of public-hermite-birkhoff (1D: a datum of order r is reproduced iff r < alpha)
predicts that u''(x_i) = y''_i, hence (L u)(x_i) = f(x_i), for alpha >= 4 but not alpha = 2.
We measure the ODE residual (L u - f)(x_i + t h) as t -> 0 on the computed solution,
evaluating u, u', u'' in 60-digit arithmetic (swimls_bvp.mpref).

Run from the repo root:  python3 -m experiments.e2_ode_at_nodes
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.mpref import evaluate_mp
from swimls_bvp.problems import problem_robin

ROOT = Path(__file__).resolve().parents[1]


def main():
    P = problem_robin()
    n = 17
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    ts = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8]
    rows = []
    for alpha in (2, 4):
        sol = solve_swimls(P, x, "embedded", 6, alpha, None)
        for t in ts:
            worst = 0.0
            for xi in x[1:-1]:
                X = xi + t * h
                # 60-digit evaluation: float64 loses digits in u'' this close to a node
                u, u1, u2 = evaluate_mp(sol.op, X, sol.data)
                res = P.p(X) * u2 + P.q(X) * u1 + P.r(X) * u - P.f(X)
                worst = max(worst, abs(res))
            rows.append(dict(alpha=alpha, t=t, max_residual=worst))
            print(f"alpha={alpha}  t={t:.0e}  max |Lu - f| near nodes = {worst:.2e}")
    out = ROOT / "results" / "e2_ode_at_nodes.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
