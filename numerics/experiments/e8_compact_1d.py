"""E8 - 1-D error versus time with compact supports: SWIMLS collocation against the strong-form
Galerkin at G = 4.

E2/E3 compared the methods with the Gaussian weight (c = 2, ~70 nonzeros per row) and dense
solvers.  Here every method uses the compactly supported bump weight with the single c of the paper's
1-D support table, the support-aware evaluator and sparse LU (quadrature_bvps/sparse1d.py), so the
timings reflect banded systems.

    weight |t|^-alpha exp(1 - 1/(1 - (t/delta)^2)), delta = c h
    embedded {y, y', y''} (y'' from the ODE), alpha = 4: c = 1.25 (m = 4), 2.0 (m = 6)
    Hermite {y, y'}, alpha = 2:                           c = 2.0  (m = 4), 3.0 (m = 6)

Methods (per problem and m):
  col y,y'          collocation, Hermite trial space, 2 Gauss points per interval
  col +ODE          collocation, embedded trial space
  strong G=4 y,y'   strong-form Galerkin (residual tested against the shape functions of the
                    unknowns, no integration by parts), 4 Gauss points per node interval,
                    Hermite trial space - the E2/E3 competitor
  strong G=4 +ODE   the same on the embedded trial space
  strong G=2 y,y'   check: in 1-D this equals col y,y' (tests/test_galerkin.py)

Problems robin (smooth) and layer (eps = 1e-3) of E1; m = 4, 6; uniform nodes n = 9 ... 8193,
each sequence stopping two refinements after its error stops improving by 2x.  Errors as in
E1/E2 (err_L2, err_nodes, ...; not timed).  Time = assembly + sparse LU, best of 3 (best of 7
under 1 s).  Reported: time, nonzeros per row and factor nonzeros to reach err_L2 = 1e-6, 1e-8,
1e-10 (log-log interpolation between runs), and the best error of each method.

Writes results/e8_compact_1d.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e8_compact_1d
"""
import csv
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from swimls_bvp.supports import paper_c
from quadrature_bvps.sparse1d import solve_collocation, solve_strong
from experiments.e1_galerkin_quadrature import errors, problems
from experiments.e6_error_vs_work_2d import reach

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193]
C = {(mode, m): paper_c(mode, m) for mode in ("embedded", "hermite") for m in (4, 6)}  # the paper table
METHODS = [("col y,y'", "col", "hermite", None), ("col +ODE", "col", "embedded", None),
           ("strong G=4 y,y'", "strong", "hermite", 4), ("strong G=4 +ODE", "strong", "embedded", 4),
           ("strong G=2 y,y'", "strong", "hermite", 2)]
TARGETS = (1e-6, 1e-8, 1e-10)
FIELDS = ["problem", "m", "method", "c", "n", "unknowns", "nnz", "nnz_per_row", "factor_nnz",
          "t_assembly", "t_solve", "t_total", "err_L2", "err_nodes", "err_u", "err_du",
          "err_H1semi", "err_dnodes"]


def run(prob, kind, mode, G, m, n):
    x = np.linspace(0.0, 1.0, n)
    c = C[mode, m]
    fn = ((lambda: solve_collocation(prob, x, mode, m, c_delta=c, adapt=False)) if kind == "col"
          else (lambda: solve_strong(prob, x, mode, m, c_delta=c, G=G, adapt=False)))
    best, sol = np.inf, None
    reps = 3
    k = 0
    while k < reps:
        t0 = time.perf_counter()
        s = fn()
        t = time.perf_counter() - t0
        if t < best:
            best, sol = t, s
        if k == 0 and t < 1.0:
            reps = 7
        k += 1
    e = errors(sol, prob)
    return dict(c=c, n=n, unknowns=sol.shape[1], nnz=sol.nnz, nnz_per_row=sol.nnz / sol.shape[0],
                factor_nnz=sol.factor_nnz, t_assembly=sol.times["assembly"],
                t_solve=sol.times["solve"], t_total=best, **e)


def main():
    path = ROOT / "results" / "e8_compact_1d.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["problem"], int(r["m"]), r["method"], int(r["n"])] = {
                k: (v if k in ("problem", "method") else float(v)) for k, v in r.items()}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(ROOT / "results" / "e8_compact_1d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results = {}
    for pname, prob, _ in [p for p in problems() if p[0] != "cubic"]:
        for m in (4, 6):
            for label, kind, mode, G in METHODS:
                rows, stall = [], 0
                for n in NS:
                    key = (pname, m, label, n)
                    if key in done:
                        r = done[key]
                    else:
                        r = run(prob, kind, mode, G, m, n)
                        r.update(problem=pname, m=m, method=label)
                        wr.writerow(r)
                        fo.flush()
                    say(f"{pname:15s} m={m} {label:16s} c={r['c']:4.2f} n={int(r['n']):5d}: "
                        f"L2 {r['err_L2']:.2e} nodes {r['err_nodes']:.2e}  nnz/row "
                        f"{r['nnz_per_row']:5.1f} factor {int(r['factor_nnz']):8d}  time "
                        f"{r['t_total']:8.4f} s [{r['t_assembly']:.4f} / {r['t_solve']:.4f}]")
                    best = min((x["err_L2"] for x in rows), default=np.inf)
                    rows.append(r)
                    stall = stall + 1 if r["err_L2"] > 0.5 * best else 0
                    if stall >= 2:
                        break
                results[pname, m, label] = rows

    for pname in dict.fromkeys(k[0] for k in results):
        for m in (4, 6):
            say(f"\n== {pname}, m = {m}: time [assembly / solve of the run reaching it], n, "
                f"nonzeros per row, factor nonzeros to reach err_L2 ==")
            for target in TARGETS:
                say(f"  err_L2 {target:g}:")
                for (p, mm, label), rows in results.items():
                    if (p, mm) != (pname, m):
                        continue
                    for r in rows:
                        r["err"] = r["err_L2"]
                    t, r = reach(rows, "t_total", target)
                    if r is None:
                        say(f"    {label:16s} not reached (best {min(x['err_L2'] for x in rows):.1e})")
                        continue
                    nn = reach(rows, "n", target)[0]
                    fz = reach(rows, "factor_nnz", target)[0]
                    say(f"    {label:16s} {t:9.4f} s [{r['t_assembly']:.4f} / {r['t_solve']:.4f}]  "
                        f"n {nn:7.0f}  nnz/row {r['nnz_per_row']:5.1f}  factor {fz:9.0f}")
            say("  best err_L2 (n, time):")
            for (p, mm, label), rows in results.items():
                if (p, mm) == (pname, m):
                    r = min(rows, key=lambda x: x["err_L2"])
                    say(f"    {label:16s} {r['err_L2']:.2e} (n = {int(r['n'])}, {r['t_total']:.3f} s)")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
