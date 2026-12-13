"""E16 - 1-D weak-form Galerkin (Gauss and VCI) with the compactly supported bump weight
(the bump is the SWIMLS default, so this redoes E2/E3's
Gaussian-weight weak-form comparison with it).

Solver: quadrature_bvps.sparse1d.solve_weak (sparse; checked against galerkin.solve_galerkin on the
same bump operator to 1e-12, tests/test_weak_bump.py).  Trial spaces Hermite {y, y'} (alpha 2) and
embedded {y, y', y''} with y'' from the ODE (alpha 4), as in E8.  Problems cubic (patch test), robin,
layer eps=1e-3 of E1; m = 4, 6.

Findings that shape the setup (stage 0, logged):
  * at the paper's supports the boundary rule enlarges the support point by point near the ends; the
    shape functions are then discontinuous and integration by parts fails (weak form ~first order).
    The weak form is therefore also run, without the rule, at c_weak = the smallest c >= paper_c on a
    0.25 grid at which every local fit is solvable (see c_weak): Galerkin's best case.
  * the bump is C-infinity but not analytic at the support edges x_j +- delta, so Gauss rules
    converge slowly; "exact" Galerkin is G = 96 per node interval.

Stage 1 - VCI rule scan (as E3): K - m in 0..4, correction support tol in {0, 1e-12}, G in
{3, 4, 6, 8}, robin and layer, n = 17..129, score = worst VCI / exact (G = 96) L2 ratio; rule chosen
at G = 4 (and reported per G).  Chosen on the test problems themselves (favours Galerkin).

Stage 2 - error vs work: per problem, m, trial space:
  col single    collocation at paper c, single support, no rule (the paper's 1-D default), 2 Gauss pts/interval
  col rule      the same with the boundary rule (E8; an option in 1-D, Q-E9)
  weak G*       weak Galerkin at c_weak, oracle G (smallest G in GS within 10% of G = 96)
  weak G=96     "exact" integration
  vci G=g       VCI at c_weak, chosen rule, g in (4, 8)
  weak@paper    weak G = 96 and VCI G = 4 at paper c with the rule (documents the failure)
uniform n = 9 ... 8193, each sequence stopping two refinements after its L2 error stops halving
(Galerkin oracle up to n = 513).  Time = assembly + sparse LU, best of 3 (7 under 1 s).

Writes results/e16_weak_bump_1d_{scan,work}.csv and .log; resumable.
Run from the repo root:  python3 -m experiments.e16_weak_bump_1d
"""
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from swimls_bvp.supports import paper_c
from quadrature_bvps.sparse1d import Local1D, solve_collocation, solve_weak
from swimls_bvp.swimls1d import SWIMLS1D
from experiments.e1_galerkin_quadrature import errors, problems
from experiments.e6_error_vs_work_2d import reach

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193]
NS_ORACLE_MAX = 513
GS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
G_EXACT = 96
SCAN_NS = (17, 33, 65, 129)
SCAN_DK, SCAN_TOL, SCAN_G = (0, 1, 2, 3, 4), (0.0, 1e-12), (3, 4, 6, 8)
MODES = ("hermite", "embedded")
DEGREES = (4, 6)
TARGETS = (1e-6, 1e-8, 1e-10)
FIELDS = ["problem", "m", "mode", "method", "c", "G", "n", "unknowns", "nnz", "nnz_per_row",
          "factor_nnz", "t_assembly", "t_solve", "t_vci", "t_total", "grown_max", "err_L2",
          "err_nodes", "err_u", "err_du", "err_H1semi", "err_dnodes"]


def c_weak(mode, m):
    """Smallest c >= paper_c (0.25 grid) at which every local fit (quadrature points, n = 9..129) is
    solvable without enlargement: no rank deficiency, at least dim P_m rows.  The rule's conditioning
    and 1.5 dim P_m thresholds are ignored, which favours Galerkin (the smallest usable support)."""
    c = paper_c(mode, m)
    while True:
        ok = True
        for n in (9, 17, 33, 65, 129):
            x = np.linspace(0, 1, n)
            op = SWIMLS1D(x, (0, 1, 2) if mode == "embedded" else (0, 1), m,
                          4 if mode == "embedded" else 2, c * (x[1] - x[0]), 1e-32, weight="bump")
            ev = Local1D(op, None)
            s = np.polynomial.legendre.leggauss(G_EXACT)[0]
            try:
                for xq in (x[:-1, None] + (x[1] - x[0]) / 2 * (s[None, :] + 1)).ravel():
                    ev.phi(xq)
            except np.linalg.LinAlgError:
                ok = False
                break
        if ok:
            return c
        c += 0.25


def timed(fn):
    best, sol, reps, k = np.inf, None, 3, 0
    while k < reps:
        t0 = time.perf_counter()
        s = fn()
        t = time.perf_counter() - t0
        if t < best:
            best, sol = t, s
        if k == 0 and t < 1.0:
            reps = 7
        k += 1
    return sol, best


def record(sol, t, prob):
    return dict(unknowns=sol.shape[1], nnz=sol.nnz, nnz_per_row=sol.nnz / sol.shape[0],
                factor_nnz=sol.factor_nnz, t_assembly=sol.times["assembly"],
                t_solve=sol.times["solve"], t_vci=sol.times.get("vci", 0.0), t_total=t,
                grown_max=sol.grown_max, **errors(sol, prob))


def main():
    out = ROOT / "results"
    log = open(out / "e16_weak_bump_1d.log", "a")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    probs = {p[0]: p for p in problems()}
    work_probs = [probs["robin"], probs["layer eps=1e-3"]]
    CW = {(mode, m): c_weak(mode, m) for mode in MODES for m in DEGREES}
    say("c_weak (smallest c at which every local fit is solvable without the rule): "
        + ", ".join(f"{k[0]} m={k[1]}: {v} (paper {paper_c(*k)})" for k, v in CW.items()))

    # ---- stage 0: patch test ------------------------------------------------------------
    name, prob, dp = probs["cubic"]
    for mode, m in itertools.product(MODES, DEGREES):
        x = np.linspace(0, 1, 33)
        Y = prob.exact(x)[0]
        for G in (2, 3, 4, 8):
            line = []
            for form, dk in (("weak", 0), ("vci", 0), ("vci", 3)):
                s = solve_weak(prob, dp, x, mode, m, c_delta=CW[mode, m], G=G, form=form,
                               vci_degree=m + dk, adapt=False)
                line.append(f"{form}{'' if form == 'weak' else f' K=m+{dk}'} {np.abs(s.y - Y).max():.1e}")
            say(f"patch {mode:8s} m={m} n=33 G={G}: " + ", ".join(line))

    # ---- stage 1: VCI rule scan ---------------------------------------------------------
    scan_csv = out / "e16_weak_bump_1d_scan.csv"
    if "--reuse-scan" in sys.argv and scan_csv.exists():
        scan = [dict(r, m=int(r["m"]), dK=int(r["dK"]), tol=float(r["tol"]), G=int(r["G"]),
                     ratio=float(r["ratio"])) for r in csv.DictReader(open(scan_csv))]
    else:
        scan = []
        for (name, prob, dp), mode, m in itertools.product(work_probs, MODES, DEGREES):
            c = CW[mode, m]
            ex = {n: errors(solve_weak(prob, dp, np.linspace(0, 1, n), mode, m, c_delta=c, G=G_EXACT, adapt=False),
                            prob)["err_L2"] for n in SCAN_NS}
            for dk, tol, G, n in itertools.product(SCAN_DK, SCAN_TOL, SCAN_G, SCAN_NS):
                s = solve_weak(prob, dp, np.linspace(0, 1, n), mode, m, c_delta=c, G=G, form="vci",
                               vci_degree=m + dk, vci_support_tol=tol, adapt=False)
                e = errors(s, prob)["err_L2"]
                scan.append(dict(problem=name, mode=mode, m=m, dK=dk, tol=tol, G=G, n=n, err_L2=e,
                                 err_L2_exact=ex[n], ratio=e / ex[n]))
            say(f"scanned {name} {mode} m={m}")
        with open(scan_csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(scan[0]))
            wr.writeheader()
            wr.writerows(scan)
    RULE = {}
    for mode in MODES:
        worst = {}
        for r in scan:
            if r["mode"] == mode:
                k = (r["dK"], r["tol"], r["G"])
                worst[k] = max(worst.get(k, 0.0), r["ratio"])
        say(f"VCI rule scan, {mode}: worst VCI / exact-Galerkin L2 ratio over problems, m, n (best 8):")
        for k in sorted(worst, key=worst.get)[:8]:
            say(f"  K = m+{k[0]}, tol {k[1]:g}, G = {k[2]}: {worst[k]:.3g}")
        for G in SCAN_G:
            k = min((k for k in worst if k[2] == G), key=worst.get)
            say(f"  best at G = {G}: K = m+{k[0]}, tol {k[1]:g}: {worst[k]:.3g}")
        RULE[mode] = min((k for k in worst if k[2] == 4), key=worst.get)[:2]
        say(f"  chosen ({mode}, judged at G = 4): K = m+{RULE[mode][0]}, tol {RULE[mode][1]:g}")

    # ---- stage 2: error vs work ----------------------------------------------------------
    path = out / "e16_weak_bump_1d_work.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["problem"], int(r["m"]), r["mode"], r["method"], int(r["n"])] = {
                k: (v if k in ("problem", "mode", "method") else float(v)) for k, v in r.items()}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()

    def series(pname, prob, dp, m, mode, label, make, nmax=NS[-1]):
        rows, stall = [], 0
        for n in NS:
            if n > nmax:
                break
            key = (pname, m, mode, label, n)
            if key in done:
                r = done[key]
            else:
                x = np.linspace(0.0, 1.0, n)
                c, G, fn = make(x)
                try:
                    sol, t = timed(fn)
                except Exception as e:                       # noqa: BLE001
                    say(f"{pname} m={m} {mode} {label} n={n}: failed ({e})")
                    break
                r = dict(problem=pname, m=m, mode=mode, method=label, c=c, G=G, n=n,
                         **record(sol, t, prob))
                wr.writerow(r)
                fo.flush()
            say(f"{pname:15s} m={m} {mode:8s} {label:12s} c={float(r['c']):4.2f} G={int(r['G']):2d} "
                f"n={int(r['n']):5d}: L2 {r['err_L2']:.2e} nodes {r['err_nodes']:.2e} nnz/row "
                f"{r['nnz_per_row']:5.1f} time {r['t_total']:.4f} s (vci {r['t_vci']:.4f})")
            best = min((x["err_L2"] for x in rows), default=np.inf)
            rows.append(r)
            stall = stall + 1 if r["err_L2"] > 0.5 * best else 0
            if stall >= 2:
                break
        return rows

    results = {}
    for (pname, prob, dp), m, mode in itertools.product(work_probs, DEGREES, MODES):
        cp, cw = paper_c(mode, m), CW[mode, m]
        dk, tol = RULE[mode]
        R = {}
        R["col single"] = series(pname, prob, dp, m, mode, "col single", lambda x: (
            cp, 2, lambda: solve_collocation(prob, x, mode, m, c_delta=cp, adapt=False)))
        R["col rule"] = series(pname, prob, dp, m, mode, "col rule", lambda x: (
            cp, 2, lambda: solve_collocation(prob, x, mode, m, c_delta=cp)))
        R[f"weak G={G_EXACT}"] = series(pname, prob, dp, m, mode, f"weak G={G_EXACT}", lambda x: (
            cw, G_EXACT, lambda: solve_weak(prob, dp, x, mode, m, c_delta=cw, G=G_EXACT, adapt=False)), 2049)
        # oracle G*: smallest G within 10 % of the G = 96 error, per n
        star = []
        for r96 in R[f"weak G={G_EXACT}"]:
            n = int(r96["n"])
            if n > NS_ORACLE_MAX:
                break
            for G in GS:
                key = (pname, m, mode, f"weak G={G}", n)
                if key in done:
                    r = done[key]
                else:
                    x = np.linspace(0.0, 1.0, n)
                    sol, t = timed(lambda: solve_weak(prob, dp, x, mode, m, c_delta=cw, G=G, adapt=False))
                    r = dict(problem=pname, m=m, mode=mode, method=f"weak G={G}", c=cw, G=G, n=n,
                             **record(sol, t, prob))
                    wr.writerow(r)
                    fo.flush()
                    done[key] = r
                if r["err_L2"] <= 1.1 * r96["err_L2"]:
                    star.append(dict(r, method="weak G*"))
                    say(f"{pname:15s} m={m} {mode:8s} weak G*      n={n:5d}: G* = {G}, L2 "
                        f"{r['err_L2']:.2e}, time {r['t_total']:.4f} s")
                    break
        R["weak G*"] = star
        for G in (4, 8):
            R[f"vci G={G}"] = series(pname, prob, dp, m, mode, f"vci G={G}", lambda x, G=G: (
                cw, G, lambda: solve_weak(prob, dp, x, mode, m, c_delta=cw, G=G, form="vci",
                                          vci_degree=m + dk, vci_support_tol=tol, adapt=False)))
        R["weak@paper G=96"] = series(pname, prob, dp, m, mode, "weak@paper G=96", lambda x: (
            cp, G_EXACT, lambda: solve_weak(prob, dp, x, mode, m, c_delta=cp, G=G_EXACT)), 513)
        R["vci@paper G=4"] = series(pname, prob, dp, m, mode, "vci@paper G=4", lambda x: (
            cp, 4, lambda: solve_weak(prob, dp, x, mode, m, c_delta=cp, G=4, form="vci",
                                      vci_degree=m + dk, vci_support_tol=tol)), 513)
        results[pname, m, mode] = R

    say("\n==== summary: time [s] / n / nnz per row to reach err_L2 ====")
    for (pname, m, mode), R in results.items():
        say(f"\n-- {pname}, m = {m}, {mode} (c paper {paper_c(mode, m)}, c_weak {CW[mode, m]}) --")
        for target in TARGETS:
            parts = []
            for label, rows in R.items():
                for r in rows:
                    r["err"] = r["err_L2"]
                t, r = reach(rows, "t_total", target)
                if r is None:
                    parts.append(f"{label}: not reached")
                else:
                    parts.append(f"{label}: {t:.3g} s, n {reach(rows, 'n', target)[0]:.0f}, "
                                 f"nnz/row {r['nnz_per_row']:.1f}")
            say(f"  {target:g}: " + " | ".join(parts))
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
