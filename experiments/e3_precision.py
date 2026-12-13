"""E3 - is the ~1e-10 error floor a precision artefact?  Same solves with the shape
functions assembled in float64 and in 40-digit arithmetic (global solve in float64).

Run from the repo root:  python3 -m experiments.e3_precision
"""
import csv
import time
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_osc, solve_swimls
from swimls_bvp.problems import problem_robin

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257]
CONFIGS = [("hermite m=6", "hermite", 6, 2), ("embedded m=6", "embedded", 6, 4),
           ("embedded m=8", "embedded", 8, 4)]


def main():
    P = problem_robin()
    rows = []
    for n in NS:
        x = np.linspace(0, 1, n)
        sol = solve_osc(P, x)
        rows.append(dict(method="osc", precision="float64", n=n,
                         err_nodes=np.max(np.abs(sol.y - P.exact(x)[0])), seconds=0.0))
    for label, mode, m, alpha in CONFIGS:
        for prec in ("float64", "mp40"):
            for n in NS:
                x = np.linspace(0, 1, n)
                t0 = time.time()
                sol = solve_swimls(P, x, mode, m, alpha, None, precision=prec)
                e = np.max(np.abs(sol.y - P.exact(x)[0]))
                rows.append(dict(method=label, precision=prec, n=n, err_nodes=e,
                                 seconds=time.time() - t0))
                print(f"{label:13s} {prec:8s} n={n:4d} nodal error {e:.2e}  "
                      f"{time.time() - t0:.1f}s", flush=True)
    out = ROOT / "results" / "e3_precision.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
