"""E7d - the 2-D strong-form G = 4 cell with a single support size.

E7 / E7c: the per-point boundary rule (support enlarged point by point near the boundary) gives
the strong form a floor at ~2.6e-12 (square, + PDE m = 6, G = 4); with a single support size it
keeps converging.  Like-for-like rerun of that cell, measured as E6/E7 (time with the
assembly / solve split, unknowns, nonzeros per row, factor nonzeros; each run in its own process,
best of 3 under 20 s; to the floor or the 7 GB / 15 min limits):
  strong G=4, single 3.0h    square system (Galerkin tests only, nodal constraints), SuperLU
  collocation, single 3.0h   CHOLMOD semi-normal equations
both with the tensor bump and no rule (3.0h is the smallest single half-width that works in the
corners for m = 6).  Summarised with E7's G = 4 rule run and E6's compact collocation (the
the paper's setting, 2.25h + rule), read from their CSVs.

Writes results/e7d_single_c.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e7d_single_c
"""
import csv
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.sparse2d import solve_square
from quadrature_bvps.strong2d import solve_square_strong
from experiments.e4_sparse2d import PROB, U
from experiments.e6_error_vs_work_2d import MEM_LIMIT, TARGETS, reach

ROOT = Path(__file__).resolve().parents[1]
SIZES = (5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129)
METHODS = ("strong G=4, single 3.0h", "collocation, single 3.0h")
TIME_LIMIT = 900.0
FIELDS = ["domain", "method", "size", "unknowns", "rows", "nnz", "factor_nnz", "err",
          "t_assembly", "t_solve", "t_total", "peak_GB"]


def run(method, n):
    t0 = time.perf_counter()
    if method.startswith("strong"):
        s = solve_square_strong(PROB, n, "embedded", 6, c_delta=3.0, cutoff=1e-16,
                                weight="bump-tensor", adapt=None, G=4, system="square")
    else:
        s = solve_square(PROB, n, "embedded", 6, c_delta=3.0, cutoff=1e-16,
                         weight="bump-tensor", method="cholmod")
    total = time.perf_counter() - t0
    ex = np.array([U(*p)[0] for p in s.nodes])
    return dict(err=np.max(np.abs(s.z.reshape(-1, 3)[:, 0] - ex)), unknowns=s.shape[1],
                rows=s.shape[0], nnz=s.nnz, factor_nnz=s.info["nnz_LU"],
                t_assembly=s.times["rows"], t_solve=s.times["solve"], t_total=total,
                peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


def timed(*args):
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        best = ex.submit(run, *args).result()
    if best["t_total"] < 20:
        for _ in range(2):
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
                r = ex.submit(run, *args).result()
            if r["t_total"] < best["t_total"]:
                best = r
    return best


def load(path, keep=lambda lab: True):
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            if r["domain"] == "square" and keep(r["method"]):
                out.setdefault(r["method"], []).append(
                    {k: (v if k in ("domain", "method") else float(v)) for k, v in r.items() if v})
    return out


def main():
    path = ROOT / "results" / "e7d_single_c.csv"
    done = {(r["method"], int(r["size"])): r for rows in load(path).values() for r in rows}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(ROOT / "results" / "e7d_single_c.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results = {}
    for method in METHODS:
        rows, stall = [], 0
        for n in SIZES:
            if (method, n) in done:
                r = done[method, n]
            else:
                if rows:
                    p = rows[-1]
                    grow = (n / p["size"]) ** 2
                    if p["peak_GB"] * grow ** 1.15 > MEM_LIMIT or p["t_total"] * grow ** 1.2 > TIME_LIMIT:
                        say(f"{method:26s} size {n}: skipped (predicted memory or time over the limit)")
                        break
                try:
                    r = timed(method, n)
                except BrokenProcessPool:
                    say(f"{method:26s} size {n}: killed (out of memory)")
                    break
                r.update(domain="square", method=method, size=n)
                wr.writerow(r)
                fo.flush()
            say(f"{method:26s} size {int(r['size']):4d}: err {r['err']:.3e}  unknowns "
                f"{int(r['unknowns']):6d}  nnz/row {r['nnz'] / r['rows']:6.1f}  factor "
                f"{r['factor_nnz'] / 1e6:7.2f}M  assembly {r['t_assembly']:8.2f} s  solve "
                f"{r['t_solve']:7.2f} s  total {r['t_total']:8.2f} s  peak {r['peak_GB']:.2f} GB")
            best = min((x["err"] for x in rows), default=np.inf)
            rows.append(r)
            stall = stall + 1 if r["err"] > 0.5 * best else 0
            if stall >= 2:
                break
        results[method] = rows
    results.update(load(ROOT / "results" / "e7_strong_galerkin_2d.csv",
                        lambda lab: lab == "Galerkin square G=4, + PDE m=6"))
    results.update(load(ROOT / "results" / "e6_error_vs_work_2d_compact.csv",
                        lambda lab: lab.startswith("SWIMLS + PDE m=6")))
    say("\n== Square, + PDE m = 6: work to reach a target error ==")
    for target in TARGETS:
        say(f"\nerror {target:g}:   time [assembly / solve of the run reaching it] | unknowns | "
            "nnz per row | factor nnz")
        for lab, rows in results.items():
            rows = sorted(rows, key=lambda r: r["size"])
            t, r = reach(rows, "t_total", target)
            if r is None:
                say(f"  {lab:46s} not reached (best {min(x['err'] for x in rows):.1e})")
                continue
            w = [reach(rows, k, target)[0] for k in ("unknowns", "factor_nnz")]
            per = r["nnz"] / r["rows"] if r.get("rows") else float("nan")
            say(f"  {lab:46s} {t:8.3f} s [{r['t_assembly']:.3f} / {r['t_solve']:.3f}] | {w[0]:7.0f} | "
                f"{per:6.1f} | {w[1]:10.0f}")
    say("\n== Best error ==")
    for lab, rows in results.items():
        r = min(rows, key=lambda x: x["err"])
        say(f"  {lab:46s} {r['err']:.2e} at size {int(r['size'])} ({r['t_total']:.1f} s)")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
