"""E21 - the paper's support table for the 1-D bump weight.

For each variant (Hermite alpha = 2, embedded alpha = 4) and m = 3..8, scan the single support
size c = delta/h and pick the smallest c that works in the solver at the ends as well as in the
interior: nodal error within 2x of the best over the scan in every test case, and finite.

Test cases (Gauss points, uniform nodes): robin at n = 17, 65, 257 and the layer problem
eps = 1e-3 at n = 129.  An earlier scan gave the interior minimum from the unit grid and found
that the ends need more; this scan settles one c per (variant, m) for the paper.

Writes results/e21_support_table.{csv,log}.  Run:  python3 -m experiments.e21_support_table
"""
import csv
import warnings
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_layer, problem_robin
from swimls_bvp.supports import PAPER_C, end_count_c

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CS = (1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5)
VAR = {"hermite": 2, "embedded": 4}
CASES = (("robin n=17", problem_robin, 17), ("robin n=65", problem_robin, 65),
         ("robin n=257", problem_robin, 257), ("layer n=129", lambda: problem_layer(1e-3), 129))


def err(mode, m, c, make, n):
    """(error, nnz per row, status): status "ok", "nonfinite" (the solve returned inf/nan), or
    "fail:<exception type>" (e.g. a local fit rejected by the double-precision solver).  A failed
    case is reported as such; its error is stored as inf only so that it never counts as best."""
    P = make()
    x = np.linspace(0.0, 1.0, n)
    try:
        s = solve_swimls(P, x, mode, m, VAR[mode], c, weight="bump")
        e = float(np.max(np.abs(s.y - P.exact(x)[0])))
        nnz = float((np.abs(s.matrix[2:]) > 0).sum(axis=1).mean())
        return (e, nnz, "ok") if np.isfinite(e) else (np.inf, nnz, "nonfinite")
    except Exception as ex:
        return np.inf, np.nan, f"fail:{type(ex).__name__}"


def main():
    rows, table, table_works = [], {}, {}
    print("columns: variant, m, c, mean non-zeros per row (robin n=257), then the max nodal error for "
          + ", ".join(name for name, _, _ in CASES) + " (Gauss points, bump weight)")
    for mode in VAR:
        for m in range(3, 9):
            errs = {}
            for c in CS:
                vals = [err(mode, m, c, mk, n) for _, mk, n in CASES]
                errs[c] = [v[0] for v in vals]
                rows.append(dict(mode=mode, m=m, c=c, nnz_row=vals[2][1],
                                 **{name: v[0] for (name, _, _), v in zip(CASES, vals)},
                                 **{name + " status": v[2] for (name, _, _), v in zip(CASES, vals)}))
                print(f"{mode:8s} m={m} c={c:4.2f} nnz={vals[2][1]:5.1f} " +
                      " ".join(f"{v[0]:.1e}" if v[2] == "ok" else f"{v[2]:>8s}" for v in vals), flush=True)
            works = next((c for c in CS if all(np.isfinite(e) for e in errs[c])), None)
            table_works[(mode, m)] = works
            best = np.min(np.array(list(errs.values())), axis=0)
            pick = next((c for c in CS if all(e <= 2 * b for e, b in zip(errs[c], best))), None)
            table[(mode, m)] = pick
            print(f"  -> {mode} m={m}: c = {pick}", flush=True)
    with open(ROOT / "results" / "e21_support_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("smallest tested c (0.25 grid) at which all four cases solve with a finite error: "
          + ", ".join(f"{k[0]} m={k[1]}: {v}" for k, v in table_works.items()))
    print("within-2x-of-best pick (not the paper's rule): "
          + ", ".join(f"{k[0]} m={k[1]}: {v}" for k, v in table.items()))
    # The paper's rule (Table support): the smallest c meeting the end count at Gauss points, which
    # is also the smallest c that works; one step more for embedded m = 5 (8-80x more accurate in
    # every case) and m = 7 (up to 7x near the round-off floor).
    print("end count c: " + ", ".join(f"{mo} m={m}: {end_count_c(mo, m)}" for mo, m in table))
    print("paper table (PAPER_C): " + ", ".join(f"{mo} m={m}: {PAPER_C[(mo, m)]}" for mo, m in table))


if __name__ == "__main__":
    main()
