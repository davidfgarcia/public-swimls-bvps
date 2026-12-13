"""E10 - 1-D error versus work: SWIMLS collocation against orthogonal spline collocation (OSC).

OSC (quadrature_bvps/osc1d.py): C^1 piecewise polynomials of degree r = 3, 4, 5 collocated at the
r - 1 Gauss points per interval; global order r + 1, nodal superconvergence 2r - 2 (r = 4, nodal
order 6, is the match for m = 6).  SWIMLS collocation as in E8: bump weight, the single c of the paper's 1-D
support table (embedded 1.25 / 2.0, Hermite 2.0 / 3.0 for
m = 4 / 6), support-aware evaluator, 2 Gauss points
per interval.  Both square banded systems, SuperLU (COLAMD) + one refinement step.

Problems robin and layer (eps = 1e-3) of E1; n = 9 ... 16385 to the floor (two refinements without a
2x gain in err_L2); time = assembly + LU, best of 3 (7 under 1 s).  Reported, for err_L2 and for
the nodal error: time / unknowns / nonzeros per row / factor nonzeros to 1e-6, 1e-8, 1e-10, and the
floors.

Assembly: OSC is assembled vectorised (NumPy), SWIMLS row by row in Python (a local least-squares
fit per point), so total time favours OSC; the solve time is reported separately.

Writes results/paper2/e10_osc_1d.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e10_osc_1d
"""
import csv
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from swimls_bvp.supports import paper_c
from quadrature_bvps.osc1d import solve_osc
from quadrature_bvps.sparse1d import solve_collocation
from experiments.e1_galerkin_quadrature import errors, problems
from experiments.e6_error_vs_work_2d import reach

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper2"
NS = [9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193, 16385]
C = {(mode, m): paper_c(mode, m) for mode in ("embedded", "hermite") for m in (4, 6)}  # the paper table
METHODS = ([(f"OSC r={r}", "osc", r) for r in (3, 4, 5)]
           + [(f"SWIMLS +ODE m={m}", "embedded", m) for m in (4, 6)]
           + [(f"SWIMLS y,y' m={m}", "hermite", m) for m in (4, 6)])
TARGETS = (1e-6, 1e-8, 1e-10)
FIELDS = ["problem", "method", "n", "unknowns", "nnz", "nnz_per_row", "factor_nnz", "t_assembly",
          "t_solve", "t_total", "err_L2", "err_nodes", "err_u", "err_du", "err_H1semi",
          "err_dnodes"]


def run(prob, kind, k, n):
    x = np.linspace(0.0, 1.0, n)
    fn = ((lambda: solve_osc(prob, x, k)) if kind == "osc"
          else (lambda: solve_collocation(prob, x, kind, k, c_delta=C[kind, k], adapt=False)))
    best, sol, reps, i = np.inf, None, 3, 0
    while i < reps:
        t0 = time.perf_counter()
        s = fn()
        t = time.perf_counter() - t0
        if t < best:
            best, sol = t, s
        if i == 0 and t < 1.0:
            reps = 7
        i += 1
    return dict(n=n, unknowns=sol.shape[1], nnz=sol.nnz, nnz_per_row=sol.nnz / sol.shape[0],
                factor_nnz=sol.factor_nnz, t_assembly=sol.times["assembly"],
                t_solve=sol.times["solve"], t_total=best, **errors(sol, prob))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "e10_osc_1d.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["problem"], r["method"], int(r["n"])] = {
                k: (v if k in ("problem", "method") else float(v)) for k, v in r.items()}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(OUT / "e10_osc_1d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results = {}
    for pname, prob, _ in [p for p in problems() if p[0] != "cubic"]:
        for label, kind, k in METHODS:
            rows, stall = [], 0
            for n in NS:
                key = (pname, label, n)
                if key in done:
                    r = done[key]
                else:
                    r = run(prob, kind, k, n)
                    r.update(problem=pname, method=label)
                    wr.writerow(r)
                    fo.flush()
                say(f"{pname:15s} {label:16s} n={int(r['n']):6d}: L2 {r['err_L2']:.2e} nodes "
                    f"{r['err_nodes']:.2e}  nnz/row {r['nnz_per_row']:5.1f} factor "
                    f"{int(r['factor_nnz']):9d}  time {r['t_total']:8.4f} s "
                    f"[{r['t_assembly']:.4f} / {r['t_solve']:.4f}]")
                best = min((x["err_L2"] for x in rows), default=np.inf)
                rows.append(r)
                stall = stall + 1 if r["err_L2"] > 0.5 * best else 0
                if stall >= 2:
                    break
            results[pname, label] = rows

    for pname in dict.fromkeys(k[0] for k in results):
        for metric in ("err_L2", "err_nodes"):
            say(f"\n== {pname}, {metric}: time [assembly / solve of the run reaching it], "
                "unknowns, nonzeros per row, factor nonzeros ==")
            for target in TARGETS:
                say(f"  {metric} {target:g}:")
                for (p, label), rows in results.items():
                    if p != pname:
                        continue
                    for r in rows:
                        r["err"] = r[metric]
                    t, r = reach(rows, "t_total", target)
                    if r is None:
                        say(f"    {label:16s} not reached (best {min(x[metric] for x in rows):.1e})")
                        continue
                    u = reach(rows, "unknowns", target)[0]
                    fz = reach(rows, "factor_nnz", target)[0]
                    say(f"    {label:16s} {t:9.4f} s [{r['t_assembly']:.4f} / {r['t_solve']:.4f}]  "
                        f"unknowns {u:8.0f}  nnz/row {r['nnz_per_row']:5.1f}  factor {fz:9.0f}")
            say(f"  best {metric} (n, time):")
            for (p, label), rows in results.items():
                if p == pname:
                    r = min(rows, key=lambda x: x[metric])
                    say(f"    {label:16s} {r[metric]:.2e} (n = {int(r['n'])}, {r['t_total']:.3f} s)")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
