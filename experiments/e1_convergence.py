"""E1 - convergence of SWIMLS collocation for second-order BVPs.

Methods (all with 2n unknowns {y_i, y'_i} and 2 Gauss collocation points per interval):
  osc        : C^1 cubic Hermite orthogonal spline collocation (baseline)
  hermite    : SWIMLS Hermite interpolant of {y_i, y'_i}
  embedded   : SWIMLS interpolant of {y_i, y'_i, y''_i}, y''_i defined by the ODE

Problems: robin (variable coefficients, Robin BCs at both ends) on uniform and jittered
nodes, and a reaction-diffusion problem with boundary layers.

Writes results/e1_convergence.csv.  Run from the repo root:  python3 -m experiments.e1_convergence
"""
import csv
import time
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_osc, solve_swimls
from swimls_bvp.problems import problem_layer, problem_robin

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257]
METHODS = [  # label, mode, degree, alpha
    ("osc", "osc", 3, None),
    ("hermite m=3", "hermite", 3, 2),
    ("hermite m=4", "hermite", 4, 2),
    ("hermite m=6", "hermite", 6, 2),
    ("embedded m=4", "embedded", 4, 4),
    ("embedded m=6", "embedded", 6, 4),
    ("embedded m=8", "embedded", 8, 4),
]
C_DELTA = None          # the paper's default: bump weight, supports.paper_c


def nodes_for(case, n, rng):
    x = np.linspace(0.0, 1.0, n)
    if case.endswith("jittered"):
        h = 1.0 / (n - 1)
        x[1:-1] += rng.uniform(-0.3, 0.3, n - 2) * h
    return x


def errors(sol, prob):
    x = sol.nodes
    Y, DY, _ = prob.exact(x)
    X = np.concatenate([np.linspace(a, b, 7)[1:-1] for a, b in zip(x[:-1], x[1:])])
    u, u1, u2 = sol.evaluate(X)
    Ye, DYe, D2Ye = prob.exact(X)
    return dict(err_nodes=np.max(np.abs(sol.y - Y)), err_dnodes=np.max(np.abs(sol.dy - DY)),
                err_u=np.max(np.abs(u - Ye)), err_du=np.max(np.abs(u1 - DYe)),
                err_d2u=np.max(np.abs(u2 - D2Ye)))


def main():
    cases = [("robin uniform", problem_robin()), ("robin jittered", problem_robin()),
             ("layer eps=1e-3", problem_layer(1e-3))]
    out = ROOT / "results" / "e1_convergence.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    for case, prob in cases:
        for label, mode, m, alpha in METHODS:
            rng = np.random.default_rng(1)
            for n in NS:
                x = nodes_for(case, n, rng)
                t0 = time.time()
                if mode == "osc":
                    sol = solve_osc(prob, x)
                else:
                    sol = solve_swimls(prob, x, mode, m, alpha, C_DELTA)
                e = errors(sol, prob)
                row = dict(case=case, method=label, n=n, h=float(np.max(np.diff(x))),
                           cond=sol.cond, seconds=time.time() - t0, **e)
                rows.append(row)
                print(f"{case:15s} {label:13s} n={n:4d} nodes {e['err_nodes']:.2e} "
                      f"u {e['err_u']:.2e} u'' {e['err_d2u']:.2e} cond {sol.cond:.1e}", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
