"""E4 - where does the observed order ~ 2*floor(m/2) come from?

Degrees m = 3..8 for both SWIMLS variants, three choices of collocation points:
  gauss2 : 2 Gauss points per interval (square system, as in E1)
  equi2  : 2 equispaced interior points per interval, s = 1/3, 2/3 (square system)
  gauss4 : 4 Gauss points per interval, least squares with the BCs as hard constraints
plus cubic Hermite OSC with the same three choices as reference.

Problems: robin (smooth; float64 floor ~5e-14 h^-2, see E3) and layer eps=1e-3 (errors
stay far above the floor up to n = 257).

Run from the repo root:  python3 -m experiments.e4_order_pattern
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_osc, solve_swimls
from swimls_bvp.problems import problem_layer, problem_robin

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257]
COLLOCATION = {"gauss2": (2, "gauss"), "equi2": (2, "equi"), "gauss4": (4, "gauss")}
VARIANTS = {"hermite": 2, "embedded": 4}          # mode -> alpha
DEGREES = [3, 4, 5, 6, 7, 8]


def main():
    problems = {"robin": problem_robin(), "layer": problem_layer(1e-3)}
    rows = []
    for pname, P in problems.items():
        for cname, (k, kind) in COLLOCATION.items():
            methods = [("osc", None, 3, None)] + [
                (f"{mode} m={m}", mode, m, a) for mode, a in VARIANTS.items() for m in DEGREES]
            for label, mode, m, alpha in methods:
                errs = []
                for n in NS:
                    x = np.linspace(0, 1, n)
                    if mode is None:
                        sol = solve_osc(P, x, k, kind)
                    else:
                        sol = solve_swimls(P, x, mode, m, alpha, None, per_interval=k, kind=kind)
                    X = np.concatenate([np.linspace(a, b, 7)[1:-1] for a, b in zip(x[:-1], x[1:])])
                    e = np.max(np.abs(sol.evaluate(X)[0] - P.exact(X)[0]))
                    errs.append(e)
                    rows.append(dict(problem=pname, collocation=cname, method=label,
                                     degree=m, n=n, h=1 / (n - 1), err_u=e))
                rates = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
                print(f"{pname:5s} {cname:6s} {label:13s} " + " ".join(f"{e:.1e}" for e in errs)
                      + " | " + " ".join(f"{r:5.2f}" for r in rates), flush=True)
    out = ROOT / "results" / "e4_order_pattern.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
