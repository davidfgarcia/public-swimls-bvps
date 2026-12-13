"""E7 - parity test of the 2*floor(m/2) order.  On a uniform grid, reflection about an
interval midpoint maps the nodes to themselves, so the leading error kernel of the
degree-m fit has parity (-1)^(m+1): odd for even m.  At collocation points placed
symmetrically in each interval the leading residuals then cancel in pairs.
Prediction: with ASYMMETRIC points, even m loses one order, odd m is unchanged; on
jittered nodes (no exact symmetry) the same.

Run from the repo root:  python3 -m experiments.e7_asymmetric_points
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_osc, solve_swimls
from swimls_bvp.problems import problem_layer, problem_robin

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257]
POINTS = {"symmetric (1/3, 2/3)": (1 / 3, 2 / 3), "asymmetric (0.15, 0.55)": (0.15, 0.55)}


def main():
    rows = []
    for pname, P in (("robin", problem_robin()), ("layer", problem_layer(1e-3))):
        for grid in ("uniform", "jittered"):
            for plabel, s in POINTS.items():
                for label, mode, m, alpha in [("osc", None, 3, None)] + [
                        (f"hermite m={m}", "hermite", m, 2) for m in (3, 4, 5, 6)] + [
                        (f"embedded m={m}", "embedded", m, 4) for m in (4, 5, 6)]:
                    rng = np.random.default_rng(7)
                    errs = []
                    for n in NS:
                        x = np.linspace(0, 1, n)
                        if grid == "jittered":
                            x[1:-1] += rng.uniform(-0.3, 0.3, n - 2) / (n - 1)
                        if mode is None:
                            sol = solve_osc(P, x, 2, s)
                        else:
                            sol = solve_swimls(P, x, mode, m, alpha, None, per_interval=2, kind=s)
                        e = np.max(np.abs(sol.y - P.exact(x)[0]))
                        errs.append(e)
                        rows.append(dict(problem=pname, grid=grid, points=plabel, method=label,
                                         n=n, err_nodes=e))
                    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
                    print(f"{pname:5s} {grid:8s} {plabel:24s} {label:13s} "
                          + " ".join(f"{e:.1e}" for e in errs) + " | "
                          + " ".join(f"{r:5.2f}" for r in rates), flush=True)
    with open(ROOT / "results" / "e7_asymmetric_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
