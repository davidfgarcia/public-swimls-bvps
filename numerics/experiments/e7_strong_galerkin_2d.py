"""E7 - strong-form Galerkin against collocation in 2-D (square), same trial space and rows.

quadrature_bvps/strong2d.py: residual Delta u_h - f tested against the shape functions of the
free unknowns over G x G Gauss points per grid cell (G = 2, 3, 4).  Two systems:
- square (primary, the classical Galerkin): Galerkin tests only, boundary through the nodal
  constraints alone, sparse LU;
- least squares (like-for-like with collocation): the same plus collocation's weighted
  boundary rows, CHOLMOD semi-normal equations (rows scaled by 1/h^2).  Trial space as in the compact E6: tensor
bump with the boundary rule, delta = 1.75h ({u, grad u} m = 4) and 2.25h (+ PDE m = 6).

Measured as in E6 (error, unknowns, rows, matrix / factor nonzeros, assembly / solve time, peak
memory; each run in its own process, best of 3 if under 20 s; sequences stop at the floor or
the 7 GB limit), and summarised together with the compact-E6 rows of the compact 9-point
scheme and of collocation (read from results/e6_error_vs_work_2d_compact.csv, not rerun).

Writes results/e7_strong_galerkin_2d.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e7_strong_galerkin_2d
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
from quadrature_bvps.strong2d import solve_square_strong
from experiments.e4_sparse2d import PROB, U
from experiments.e6_error_vs_work_2d import MEM_LIMIT, TARGETS, reach

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {4: ("hermite", 1.75), 6: ("embedded", 2.25)}
SIZES = {4: (9, 13, 17, 25, 33, 49, 65, 97, 129, 161),
         6: (5, 7, 9, 13, 17, 25, 33, 49, 65, 97)}
FIELDS = ["domain", "method", "size", "unknowns", "rows", "nnz", "factor_nnz", "err",
          "t_assembly", "t_solve", "t_total", "peak_GB"]


TIME_LIMIT = 900.0                     # s; skip a run predicted (x size^2.4) to exceed it


def label(m, G, system):
    base = "{u, grad u} m=4" if m == 4 else "+ PDE m=6"
    return f"Galerkin {'square' if system == 'square' else 'lsq'} G={G}, {base}"


def run(m, G, system, n):
    mode, c = SETTINGS[m]
    t0 = time.perf_counter()
    s = solve_square_strong(PROB, n, mode, m, c_delta=c, cutoff=1e-16, weight="bump-tensor",
                            adapt=dict(rows=1.5, cond=1e8), G=G, system=system)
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


def load(path):
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            out[r["domain"], r["method"], int(r["size"])] = {
                k: (v if k in ("domain", "method") else float(v)) for k, v in r.items() if v}
    return out


def main():
    path = ROOT / "results" / "e7_strong_galerkin_2d.csv"
    done = load(path)
    stops_path = ROOT / "results" / "e7_strong_galerkin_2d_stops.txt"   # OOM / skip, kept on resume
    stops = set(stops_path.read_text().split("\n")) if stops_path.exists() else set()

    def stop(lab, n, why):
        say(f"{lab:40s} size {n}: {why}")
        with open(stops_path, "a") as fh:
            fh.write(f"{lab}|{n}|{why}\n")
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if not done:
        wr.writeheader()
    log = open(ROOT / "results" / "e7_strong_galerkin_2d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def show(lab, r):
        say(f"{lab:40s} size {int(r['size']):4d}: err {r['err']:.3e}  unknowns "
            f"{int(r['unknowns']):7d}  nnz {r['nnz'] / 1e6:6.2f}M ({r['nnz'] / r['rows']:5.1f}/row)"
            f"  factor {r['factor_nnz'] / 1e6:7.2f}M  assembly {r['t_assembly']:8.3f} s  solve "
            f"{r['t_solve']:8.3f} s  total {r['t_total']:8.3f} s  peak {r['peak_GB']:.2f} GB")

    results = {}
    for system in ("square", "lsq"):
      for m in (4, 6):
        for G in (2, 3, 4):
            lab = label(m, G, system)
            rows, stall = [], 0
            for n in SIZES[m]:
                key = ("square", lab, n)
                prior = [x for x in stops if x.startswith(f"{lab}|{n}|")]
                if prior:
                    say(f"{lab:40s} size {n}: {prior[0].split('|')[2]} (earlier run)")
                    break
                if key in done:
                    r = done[key]
                else:
                    if rows:
                        p = rows[-1]
                        pred = p["peak_GB"] * ((n / p["size"]) ** 2) ** 1.15
                        if pred > MEM_LIMIT:
                            stop(lab, n, f"skipped, predicted peak {pred:.1f} GB")
                            break
                        tpred = p["t_total"] * (n / p["size"]) ** 2.4
                        if tpred > TIME_LIMIT:
                            stop(lab, n, f"skipped, predicted time {tpred:.0f} s")
                            break
                    try:
                        r = timed(m, G, system, n)
                    except BrokenProcessPool:
                        stop(lab, n, "killed (out of memory)")
                        break
                    r.update(domain="square", method=lab, size=n)
                    wr.writerow(r)
                    fo.flush()
                show(lab, r)
                best = min((x["err"] for x in rows), default=np.inf)
                rows.append(r)
                stall = stall + 1 if r["err"] > 0.5 * best else 0
                if stall >= 2:
                    break
            results[lab] = rows

    # the compact-E6 rows of FD and collocation on the square, for the comparison
    e6 = load(ROOT / "results" / "e6_error_vs_work_2d_compact.csv")
    for (dom, lab, n), r in sorted(e6.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        if dom == "square":
            results.setdefault(lab, []).append(r)
    say("\n== Square: work to reach a target error (log-log interpolation between runs) ==")
    for target in TARGETS:
        say(f"\nerror {target:g}:   wall time [assembly / solve of the run reaching it] | unknowns "
            "| matrix nnz (per row) | factor nnz")
        for lab, rows in results.items():
            t, r = reach(rows, "t_total", target)
            if r is None:
                say(f"  {lab:40s} not reached (best {min(x['err'] for x in rows):.1e})")
                continue
            w = [reach(rows, k, target)[0] for k in ("unknowns", "nnz", "factor_nnz")]
            say(f"  {lab:40s} {t:9.3f} s [{r['t_assembly']:.3f} / {r['t_solve']:.3f}] | "
                f"{w[0]:9.0f} | {w[1]:11.0f} ({r['nnz'] / r['rows']:5.1f}) | {w[2]:11.0f}")
    say(f"\n== Best error within {MEM_LIMIT:g} GB ==")
    for lab, rows in results.items():
        r = min(rows, key=lambda x: x["err"])
        say(f"  {lab:40s} err {r['err']:.2e} at size {int(r['size'])}: {r['t_total']:.2f} s, "
            f"{int(r['unknowns'])} unknowns, {r['nnz'] / r['rows']:.0f} nnz/row, factor "
            f"{r['factor_nnz'] / 1e6:.1f}M, peak {r['peak_GB']:.2f} GB")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
