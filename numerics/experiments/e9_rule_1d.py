"""E9 - does 1-D collocation gain anything from the boundary rule?

E8 infrastructure (bump weight, support-aware evaluator, sparse LU).  Collocation only, on the
Hermite {y, y'} and embedded {y, y', y''} trial spaces, m = 4 and 6, problems robin and layer
(eps = 1e-3).  Three support settings per case:

  single c       the paper's 1-D support table (the smallest c
                 on a 0.25 grid whose one-sided end support holds >= m + 1 data):
                 embedded 1.25 / 2.0, Hermite 2.0 / 3.0 (m = 4 / 6)
  rule, c_int    the smallest interior support (embedded 1.25 / 1.75,
                 Hermite 1.75 / 2.5) with the per-point rule of 2-D: a point whose local fit has
                 fewer than 1.5 (m + 1) rows, is rank deficient or has cond G > 1e8 gets its
                 support enlarged by 1.15x until it passes (at most 4x)
  rule, single c control: the rule on top of the single c

(for embedded m = 4 the interior minimum equals the single c, so "rule, c_int" is the control.)
n = 9 ... 8193 to the floor (two refinements without a 2x gain); err_L2 and nodal error; time =
assembly + LU, best of 3 (7 under 1 s).  Reported: error at equal n, time / n / nonzeros per row to
err_L2 = 1e-8 and 1e-10, best error, and the largest support factor the rule used.

Writes results/paper2/e9_rule_1d.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e9_rule_1d
"""
import csv
import time
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from swimls_bvp.supports import paper_c
from quadrature_bvps.sparse1d import solve_collocation
from experiments.e1_galerkin_quadrature import errors, problems
from experiments.e6_error_vs_work_2d import reach

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper2"
NS = [9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193]
C_SINGLE = {(mode, m): paper_c(mode, m) for mode in ("embedded", "hermite") for m in (4, 6)}  # the paper table
C_INT = {("embedded", 4): 1.25, ("embedded", 6): 1.75, ("hermite", 4): 1.75, ("hermite", 6): 2.5}
TARGETS = (1e-8, 1e-10)
FIELDS = ["problem", "m", "mode", "variant", "c", "n", "unknowns", "nnz", "nnz_per_row",
          "factor_nnz", "grown_max", "t_assembly", "t_solve", "t_total", "err_L2", "err_nodes",
          "err_u", "err_du", "err_H1semi", "err_dnodes", "status"]


def variants(mode, m):
    out = [("single c", C_SINGLE[mode, m], False)]
    if C_INT[mode, m] != C_SINGLE[mode, m]:
        out.append(("rule, c_int", C_INT[mode, m], True))
    out.append(("rule, single c", C_SINGLE[mode, m], True))
    return out


def run(prob, mode, m, c, adapt, n):
    x = np.linspace(0.0, 1.0, n)
    best, sol, reps, k = np.inf, None, 3, 0
    while k < reps:
        t0 = time.perf_counter()
        s = solve_collocation(prob, x, mode, m, c_delta=c, adapt=adapt)
        t = time.perf_counter() - t0
        if t < best:
            best, sol = t, s
        if k == 0 and t < 1.0:
            reps = 7
        k += 1
    e = errors(sol, prob)
    return dict(c=c, n=n, unknowns=sol.shape[1], nnz=sol.nnz, nnz_per_row=sol.nnz / sol.shape[0],
                factor_nnz=sol.factor_nnz, grown_max=sol.grown_max,
                t_assembly=sol.times["assembly"], t_solve=sol.times["solve"], t_total=best,
                status="ok", **e)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "e9_rule_1d.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["problem"], int(r["m"]), r["mode"], r["variant"], int(r["n"])] = {
                k: (v if k in ("problem", "mode", "variant", "status") else float(v))
                for k, v in r.items() if v != ""}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(OUT / "e9_rule_1d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results = {}
    for pname, prob, _ in [p for p in problems() if p[0] != "cubic"]:
        for m in (4, 6):
            for mode in ("embedded", "hermite"):
                for vname, c, adapt in variants(mode, m):
                    rows, stall = [], 0
                    for n in NS:
                        key = (pname, m, mode, vname, n)
                        if key in done:
                            r = done[key]
                        else:
                            try:
                                r = run(prob, mode, m, c, adapt, n)
                            except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
                                r = dict(c=c, n=n, status=f"failed: {exc}")
                            r.update(problem=pname, m=m, mode=mode, variant=vname)
                            wr.writerow(r)
                            fo.flush()
                        if r["status"] != "ok":
                            say(f"{pname:6s} m={m} {mode:8s} {vname:15s} c={c:4.2f} n={n:5d}: "
                                f"{r['status']}")
                            break
                        say(f"{pname:6s} m={m} {mode:8s} {vname:15s} c={c:4.2f} n={int(r['n']):5d}: "
                            f"L2 {r['err_L2']:.2e} nodes {r['err_nodes']:.2e}  nnz/row "
                            f"{r['nnz_per_row']:5.1f} grown {r['grown_max']:.2f}  time "
                            f"{r['t_total']:8.4f} s")
                        best = min((x["err_L2"] for x in rows), default=np.inf)
                        rows.append(r)
                        stall = stall + 1 if r["err_L2"] > 0.5 * best else 0
                        if stall >= 2:
                            break
                    results[pname, m, mode, vname] = rows

    for pname in dict.fromkeys(k[0] for k in results):
        for m in (4, 6):
            for mode in ("embedded", "hermite"):
                keys = [k for k in results if k[:3] == (pname, m, mode)]
                say(f"\n== {pname}, m = {m}, {mode} ==")
                say("  err_L2 at equal n:  n  " + "  ".join(f"{k[3]:>15s}" for k in keys))
                for n in NS:
                    vals = []
                    for k in keys:
                        r = [x for x in results[k] if int(x["n"]) == n]
                        vals.append(f"{r[0]['err_L2']:15.2e}" if r else f"{'-':>15s}")
                    if any(v.strip() != "-" for v in vals):
                        say(f"  {n:22d}  " + "  ".join(vals))
                for target in TARGETS:
                    say(f"  to err_L2 {target:g}: time, n, nnz per row")
                    for k in keys:
                        rows = results[k]
                        if not rows:
                            say(f"    {k[3]:15s} failed")
                            continue
                        for r in rows:
                            r["err"] = r["err_L2"]
                        t, r = reach(rows, "t_total", target)
                        if r is None:
                            say(f"    {k[3]:15s} not reached (best {min(x['err_L2'] for x in rows):.1e})")
                            continue
                        say(f"    {k[3]:15s} {t:9.4f} s  n {reach(rows, 'n', target)[0]:7.0f}  "
                            f"nnz/row {r['nnz_per_row']:5.1f}")
                say("  best err_L2 (n, time), largest support factor:")
                for k in keys:
                    rows = results[k]
                    if rows:
                        r = min(rows, key=lambda x: x["err_L2"])
                        say(f"    {k[3]:15s} {r['err_L2']:.2e} (n = {int(r['n'])}, "
                            f"{r['t_total']:.3f} s), grown {max(x['grown_max'] for x in rows):.2f}")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
