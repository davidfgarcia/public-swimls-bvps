"""E7b - strong-form Galerkin on the disk.

quadrature_bvps/strong2d.py `solve_disk_strong`: + PDE m = 6 with the tensor bump, hard boundary
constraints as in E6, the residual tested against the shape functions of the free unknowns on a
background quadrature over the curved isoparametric P3 mesh of the FEM baseline (no cut cells;
degree-7 triangle rule, 13 points, the counterpart of G = 4; mesh one level finer than the one
closest to h, mean edge h/1.4-h/2; rotated by 0.1234 rad so no quadrature point lands on a grid
node), square system, sparse LU.  Two supports:
- no rule, a single half-width 3.0h (primary: the boundary rule's per-point supports cost the
  strong form accuracy, E7 / E8);
- the paper's collocation setting, 2.25h + boundary rule (for comparison).
A first pass with a mesh near h and the rule (results/e7b_disk_firstpass_coarse_quadrature.*)
converged erratically: the background quadrature under-resolved the compact trial functions.

Measured as E6/E7 (each run in its own process, best of 3 under 20 s; sequences stop at the floor,
7 GB or 15 min per run) and summarised with the E6 disk rows of collocation (tensor + rule) and P3
FEM (from results/e6_error_vs_work_2d_compact_disk_tensor.csv; not rerun).

Writes results/e7b_strong_galerkin_disk.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e7b_strong_galerkin_disk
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
from quadrature_bvps.strong2d import solve_disk_strong
from experiments.e4_sparse2d import F, U
from experiments.e6_error_vs_work_2d import MEM_LIMIT, TARGETS, reach

ROOT = Path(__file__).resolve().parents[1]
SIZES = (9, 13, 17, 25, 33, 49, 73, 97, 129)
VARIANTS = (("no rule 3.0h", 3.0, None), ("rule 2.25h", 2.25, {}))
TIME_LIMIT = 900.0
FIELDS = ["domain", "method", "size", "unknowns", "rows", "nnz", "factor_nnz", "err",
          "t_assembly", "t_solve", "t_total", "peak_GB", "quad_points"]


def label(name):
    return f"Galerkin square, + PDE m=6 tensor, {name}"


def run(name, n):
    _, c, ad = [v for v in VARIANTS if v[0] == name][0]
    t0 = time.perf_counter()
    s = solve_disk_strong(F, U, n, "embedded", 6, c_delta=c, cutoff=1e-16,
                          weight="bump-tensor", adapt=ad, order=7)
    total = time.perf_counter() - t0
    ex = np.array([U(*p)[0] for p in s.nodes])
    return dict(err=np.max(np.abs(s.z[0::3] - ex)), unknowns=s.shape[1], rows=s.shape[0],
                nnz=s.nnz, factor_nnz=s.info["nnz_LU"], t_assembly=s.times["rows"],
                t_solve=s.times["solve"], t_total=total, quad_points=s.info["quad_points"],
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


def load(path):
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            out[r["domain"], r["method"], int(r["size"])] = {
                k: (v if k in ("domain", "method") else float(v)) for k, v in r.items() if v}
    return out


def main():
    path = ROOT / "results" / "e7b_strong_galerkin_disk.csv"
    done = load(path)
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(ROOT / "results" / "e7b_strong_galerkin_disk.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def show(lab, r):
        say(f"{lab:52s} size {int(r['size']):4d}: err {r['err']:.3e}  unknowns {int(r['unknowns']):6d}"
            f"  nnz/row {r['nnz'] / r['rows']:6.1f}  factor {r['factor_nnz'] / 1e6:7.2f}M  assembly "
            f"{r['t_assembly']:8.2f} s  solve {r['t_solve']:7.2f} s  total {r['t_total']:8.2f} s"
            f"  peak {r['peak_GB']:.2f} GB")

    results = {}
    for name, _, _ in VARIANTS:
        lab = label(name)
        rows, stall = [], 0
        for n in SIZES:
            key = ("disk", lab, n)
            if key in done:
                r = done[key]
            else:
                if rows:
                    p = rows[-1]
                    grow = (n / p["size"]) ** 2
                    if p["peak_GB"] * grow ** 1.15 > MEM_LIMIT or p["t_total"] * grow ** 1.2 > TIME_LIMIT:
                        say(f"{lab:52s} size {n}: skipped (predicted memory or time over the limit)")
                        break
                try:
                    r = timed(name, n)
                except BrokenProcessPool:
                    say(f"{lab:52s} size {n}: killed (out of memory)")
                    break
                r.update(domain="disk", method=lab, size=n)
                wr.writerow(r)
                fo.flush()
            show(lab, r)
            best = min((x["err"] for x in rows), default=np.inf)
            rows.append(r)
            stall = stall + 1 if r["err"] > 0.5 * best else 0
            if stall >= 2:
                break
        results[lab] = rows
    e6 = load(ROOT / "results" / "e6_error_vs_work_2d_compact_disk_tensor.csv")
    for (dom, lab, n), r in sorted(e6.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        if dom == "disk" and ("PDE m=6" in lab or "P3" in lab):
            results.setdefault(lab, []).append(r)
    say("\n== Disk: work to reach a target error (log-log interpolation between runs) ==")
    for target in TARGETS:
        say(f"\nerror {target:g}:   wall time [assembly / solve of the run reaching it] | unknowns "
            "| nnz per row | factor nnz")
        for lab, rows in results.items():
            t, r = reach(rows, "t_total", target)
            if r is None:
                say(f"  {lab:52s} not reached (best {min(x['err'] for x in rows):.1e})")
                continue
            w = [reach(rows, k, target)[0] for k in ("unknowns", "factor_nnz")]
            per = r["nnz"] / r["rows"] if r.get("rows") else float("nan")
            say(f"  {lab:52s} {t:9.3f} s [{r['t_assembly']:.3f} / {r['t_solve']:.3f}] | {w[0]:8.0f} | "
                f"{per:6.1f} | {w[1]:11.0f}")
    say(f"\n== Best error within {MEM_LIMIT:g} GB ==")
    for lab, rows in results.items():
        r = min(rows, key=lambda x: x["err"])
        say(f"  {lab:52s} err {r['err']:.2e} at size {int(r['size'])}: {r['t_total']:.1f} s, "
            f"{int(r['unknowns'])} unknowns")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
