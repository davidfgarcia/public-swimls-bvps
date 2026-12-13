"""E3 - the strongest Galerkin competitor: variationally consistent integration (VCI).

E1 showed that the weak form at low quadrature order fails the discrete integration-by-
parts identity; E2 showed collocation beating Galerkin at equal wall time, with Galerkin
using plain Gauss rules at an oracle G.  Here the test-function derivatives are
corrected (galerkin.vci_derivatives) so the identity holds for polynomials up to degree
K, which is what makes low-order rules usable in meshfree Galerkin.

Stage 1 - rule scan.  K - m in {0..4}, correction support cut at {0, 1e-12, 1e-8} of
each test function's maximum, G in {3, 4}; robin and layer, m = 4 and 6, n = 17..129.
Score: worst ratio of the VCI L2 error to the exactly integrated (G = 24) Galerkin
error.  The rule with the smallest worst score is used in stage 2.  It is chosen on the
same problems, which favours Galerkin - intended, since this is its best case.

Stage 2 - error vs work, as E2: collocation (y, y' and + ODE), weak Galerkin at the
oracle G* of E2, and VCI at G = 3 and 4 with the stage-1 rule.  Also the patch test
(cubic) for VCI at every G.

Stage 2 also records the time spent in the VCI correction itself (column vci_seconds),
so the comparison can be repeated with the correction counted as free - a best case
for any faster implementation of it.

Writes results/e3_vci_scan.csv, results/e3_vci_work.csv and results/e3_vci.log.
Run from the repo root:  python3 -m experiments.e3_vci          (~35 min)
                         python3 -m experiments.e3_vci --reuse-scan   (stage 1 from the CSV)
"""
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401  (puts swimls_bvp on the path)
import quadrature_bvps.galerkin as galerkin
from quadrature_bvps.galerkin import ShapeCache, solve_galerkin
from swimls_bvp.bvp import solve_swimls
from swimls_bvp.swimls1d import SWIMLS1D
from experiments.e1_galerkin_quadrature import errors, problems
from experiments.e2_error_vs_work import C_DELTA, GS, NS_COL, NS_GAL, REPS, no_cond, timed

ROOT = Path(__file__).resolve().parents[1]
SCAN_NS = (17, 33, 65, 129)
SCAN_DK = (0, 1, 2, 3, 4)
SCAN_TOL = (0.0, 1e-12, 1e-8)
SCAN_G = (3, 4)
DEGREES = (4, 6)


def timed_vci(fn):
    """Best-of-REPS wall time of fn, and the time spent in vci_derivatives in that run."""
    inner = galerkin.vci_derivatives
    acc = [0.0]

    def wrapped(*a, **k):
        t0 = time.perf_counter()
        out = inner(*a, **k)
        acc[0] += time.perf_counter() - t0
        return out

    galerkin.vci_derivatives = wrapped
    best = (np.inf, 0.0, None)
    try:
        with no_cond():
            for _ in range(REPS):
                acc[0] = 0.0
                t0 = time.perf_counter()
                sol = fn()
                t = time.perf_counter() - t0
                if t < best[0]:
                    best = (t, acc[0], sol)
    finally:
        galerkin.vci_derivatives = inner
    return best[2], best[0], best[1]


def main():
    reuse_scan = "--reuse-scan" in sys.argv[1:]
    probs = problems()
    cubic = [p for p in probs if p[0] == "cubic"][0]
    work_probs = [p for p in probs if p[0] != "cubic"]
    log = open(ROOT / "results" / "e3_vci.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")

    # ---- stage 0: patch test --------------------------------------------------------
    name, prob, dp = cubic
    for m in DEGREES:
        for n in (17, 65):
            x = np.linspace(0, 1, n)
            Y = prob.exact(x)[0]
            for G in (2, 3, 4):
                for dk in (0, 3):
                    s = solve_galerkin(prob, x, "vci", m, 2, C_DELTA, G=G, dp=dp,
                                       vci_degree=m + dk, vci_support_tol=1e-12)
                    say(f"patch m={m} n={n} G={G} K=m+{dk}: max nodal error "
                        f"{np.max(np.abs(s.y - Y)):.1e}")

    # ---- stage 1: rule scan ------------------------------------------------------------
    scan = []
    scan_csv = ROOT / "results" / "e3_vci_scan.csv"
    if reuse_scan:
        scan = [dict(r, dK=int(r["dK"]), tol=float(r["tol"]), G=int(r["G"]),
                     ratio=float(r["ratio"])) for r in csv.DictReader(open(scan_csv))]
        say(f"rule scan reused from {scan_csv.name}")
    for name, prob, dp in ([] if reuse_scan else work_probs):
        for m in DEGREES:
            caches = {n: ShapeCache(SWIMLS1D(np.linspace(0, 1, n), (0, 1), m, 2,
                                             C_DELTA / (n - 1))) for n in SCAN_NS}
            exact = {n: errors(solve_galerkin(prob, np.linspace(0, 1, n), "weak", m, 2,
                                              C_DELTA, G=24, dp=dp, cache=caches[n]),
                               prob)["err_L2"] for n in SCAN_NS}
            for dk, tol, G in itertools.product(SCAN_DK, SCAN_TOL, SCAN_G):
                for n in SCAN_NS:
                    s = solve_galerkin(prob, np.linspace(0, 1, n), "vci", m, 2, C_DELTA,
                                       G=G, dp=dp, cache=caches[n], vci_degree=m + dk,
                                       vci_support_tol=tol)
                    e = errors(s, prob)["err_L2"]
                    scan.append(dict(problem=name, m=m, dK=dk, tol=tol, G=G, n=n,
                                     err_L2=e, err_L2_exact=exact[n], ratio=e / exact[n]))
            say(f"scanned {name} m={m}")
    if not reuse_scan:
        with open(scan_csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(scan[0]))
            wr.writeheader()
            wr.writerows(scan)
    worst = {}
    for r in scan:
        key = (r["dK"], r["tol"], r["G"])
        worst[key] = max(worst.get(key, 0.0), r["ratio"])
    say("rule scan, worst VCI/exact-Galerkin L2 ratio over problems, m and n:")
    for key in sorted(worst, key=worst.get):
        say(f"  K = m+{key[0]}, support tol {key[1]:g}, G = {key[2]}: {worst[key]:.0f}")
    by_rule = {(dk, tol): worst[(dk, tol, 4)] for dk, tol in itertools.product(SCAN_DK, SCAN_TOL)}
    dk_best, tol_best = min(by_rule, key=by_rule.get)        # judged at G = 4
    say(f"chosen rule: K = m+{dk_best}, support tol {tol_best:g}")

    # ---- stage 2: error vs work -------------------------------------------------------
    rows = []

    def emit(row):
        rows.append(row)
        say(f"{row['problem']:15s} m={row['m']} {row['method']:12s} n={row['n']:4d} "
            f"G={row['G']:>2} time {row['seconds']:.3f}s L2 {row['err_L2']:.2e}")

    for name, prob, dp in work_probs:
        for m in DEGREES:
            base = dict(problem=name, m=m)
            for label, mode, alpha in (("col y,y'", "hermite", 2), ("col +ODE", "embedded", 4)):
                for n in NS_COL:
                    x = np.linspace(0.0, 1.0, n)
                    sol, t = timed(lambda: solve_swimls(prob, x, mode, m, alpha, C_DELTA, weight="gauss"))
                    emit(dict(base, method=label, n=n, G=2, seconds=t, vci_seconds=0.0,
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
                emit(dict(base, method="weak G*", n=n, G=Gstar, seconds=res[Gstar][0],
                          vci_seconds=0.0, **res[Gstar][1]))
                for G in (3, 4):
                    sol, t, tc = timed_vci(lambda: solve_galerkin(
                        prob, x, "vci", m, 2, C_DELTA, G=G, dp=dp,
                        vci_degree=m + dk_best, vci_support_tol=tol_best))
                    emit(dict(base, method=f"vci G={G}", n=n, G=G, seconds=t,
                              vci_seconds=tc, **errors(sol, prob)))
    with open(ROOT / "results" / "e3_vci_work.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    log.close()


if __name__ == "__main__":
    main()
