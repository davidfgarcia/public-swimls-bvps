"""E2 - error versus work: SWIMLS collocation vs SWIMLS Galerkin.

E1 compared the methods at equal n, where accurately integrated Galerkin wins. Here they
are compared at equal cost.  Work is measured two ways:
  evals : shape-function evaluations (phi, phi', phi'' at one point), the assembly cost
  time  : wall time of a full solve (assembly + linear solve), best of REPS = 7 runs.  The
          condition-number estimate both solvers compute for diagnostics is disabled
          while timing (it is an SVD, not part of solving).

Methods
  col y,y'      : collocation, SWIMLS Hermite {y, y'}, alpha = 2, 2 Gauss points/interval
  col +ODE      : collocation, SWIMLS {y, y', y''} with y'' from the ODE, alpha = 4
  weak G*       : weak Galerkin at the smallest G in GS whose L2 error is within 10% of
                  the G = 24 error for that n (an oracle choice that favours Galerkin:
                  in practice G is not known in advance)
  weak G=8, 16  : weak Galerkin at fixed G
  strong G=4    : strong-form Galerkin (no integration by parts), G = 4

Problems: robin (smooth) and layer (eps = 1e-3) of E1; m = 4 and 6; uniform nodes.
Writes results/e2_error_vs_work.csv and .log.
Run from the repo root:  python3 -m experiments.e2_error_vs_work
"""
import contextlib
import csv
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401  (puts swimls_bvp on the path)
from swimls_bvp.bvp import solve_swimls
from quadrature_bvps.galerkin import solve_galerkin
from experiments.e1_galerkin_quadrature import errors, problems

ROOT = Path(__file__).resolve().parents[1]
NS_COL = [9, 17, 33, 65, 129, 257, 513]
NS_GAL = [9, 17, 33, 65, 129]
GS = [2, 3, 4, 6, 8, 12, 16, 24]
DEGREES = [4, 6]
C_DELTA = 2.0
REPS = 7


@contextlib.contextmanager
def no_cond():
    saved = np.linalg.cond
    np.linalg.cond = lambda *a, **k: np.nan
    try:
        yield
    finally:
        np.linalg.cond = saved


def timed(fn):
    best, sol = np.inf, None
    with no_cond():
        for _ in range(REPS):
            t0 = time.perf_counter()
            sol = fn()
            best = min(best, time.perf_counter() - t0)
    return sol, best


def main():
    probs = [p for p in problems() if p[0] != "cubic"]
    rows = []
    log = open(ROOT / "results" / "e2_error_vs_work.log", "w")

    def emit(row):
        rows.append(row)
        line = (f"{row['problem']:15s} m={row['m']} {row['method']:12s} n={row['n']:4d} "
                f"G={row['G']:>2} evals {row['evals']:6d} time {row['seconds']:.3f}s "
                f"L2 {row['err_L2']:.2e} nodes {row['err_nodes']:.2e}")
        print(line, flush=True)
        log.write(line + "\n")

    for name, prob, dp in probs:
        for m in DEGREES:
            base = dict(problem=name, m=m)
            for label, mode, alpha in (("col y,y'", "hermite", 2), ("col +ODE", "embedded", 4)):
                for n in NS_COL:
                    x = np.linspace(0.0, 1.0, n)
                    sol, t = timed(lambda: solve_swimls(prob, x, mode, m, alpha, C_DELTA, weight="gauss"))
                    emit(dict(base, method=label, n=n, G=2, evals=2 * (n - 1), seconds=t,
                              **errors(sol, prob)))
            for n in NS_GAL:
                x = np.linspace(0.0, 1.0, n)
                res = {}
                for G in GS:
                    sol, t = timed(lambda: solve_galerkin(prob, x, "weak", m, 2, C_DELTA,
                                                          G=G, dp=dp))
                    res[G] = (t, errors(sol, prob))
                ref = res[GS[-1]][1]["err_L2"]
                Gstar = min(G for G in GS if res[G][1]["err_L2"] <= 1.1 * ref)
                for label, G in (("weak G*", Gstar), ("weak G=8", 8), ("weak G=16", 16)):
                    t, e = res[G]
                    emit(dict(base, method=label, n=n, G=G, evals=G * (n - 1), seconds=t, **e))
                sol, t = timed(lambda: solve_galerkin(prob, x, "strong", m, 2, C_DELTA, G=4))
                emit(dict(base, method="strong G=4", n=n, G=4, evals=4 * (n - 1), seconds=t,
                          **errors(sol, prob)))

    out = ROOT / "results" / "e2_error_vs_work.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    log.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
