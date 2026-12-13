"""E4 - the sparse 2-D solver: reproduce the dense 2-D solvers of `swimls_bvp`, then go to n >= 100.

Solver: quadrature_bvps/sparse2d.py (row-mode evaluator, sparse assembly, corrected
semi-normal equations with CHOLMOD, or SuperLU if scikit-sparse is missing).  Same
formulations as the dense solvers of `swimls_bvp/poisson2d.py`.

Part A - reproduction.  Every (method, n) of the dense square (n = 5..33) and
(disk, n = 7..49) is solved again and its nodal error compared with the one in
../results/e16_poisson_square.csv and e17_poisson_disk.csv of the parent repository (part A needs them;
the problem definition F, U, PROB is also used by E6 and E11).
Part B - scaling.  {u, grad u} m = 4 and + PDE m = 6 on the square at n = 65, 97, 101 and
on the disk at n = 73, 97 (the disk with n has ~pi/4 of the square's nodes), with assembly
and solve times, matrix sizes, factor size and peak memory.

Every case runs in a fresh process (memory is released between cases and the peak memory
reported is the case's own), and the CSV and log are written row by row.
Part C - hard boundary constraints on the disk (`hard=True`: u and the tangential
derivative exact at boundary nodes) against the least-squares boundary rows.

Writes results/e4_sparse2d.{csv,log}.
Run from the repo root:  python3 -m experiments.e4_sparse2d      (~1.5 h on 2 cores)
"""
import csv
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.sparse2d import solve_disk, solve_square
from swimls_bvp.poisson2d import Poisson2D

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT.parent / "results"
U = lambda x, y: (np.sin(2 * x + 1) * np.cosh(y), 2 * np.cos(2 * x + 1) * np.cosh(y),
                  np.sin(2 * x + 1) * np.sinh(y))
F = lambda x, y: -3 * np.sin(2 * x + 1) * np.cosh(y)
PROB = Poisson2D(f=F, g=U, exact=U)
LABEL = {"hermite m=3": ("hermite", 3, 2), "hermite m=4": ("hermite", 4, 2),
         "hermite m=5": ("hermite", 5, 2), "hermite m=6": ("hermite", 6, 2),
         "embedded m=4": ("embedded", 4, 4), "embedded m=5": ("embedded", 5, 4),
         "embedded m=6": ("embedded", 6, 4), "embedded m=6, alpha=2": ("embedded", 6, 2)}


def method():
    try:
        from sksparse.cholmod import cho_factor  # noqa: F401
        return "cholmod"
    except ImportError:
        return "csne"


def run(domain, label, n, hard=False):
    mode, m, alpha = LABEL[label]
    t0 = time.perf_counter()
    if domain == "square":
        s = solve_square(PROB, n, mode, m, alpha, method=method())
    else:
        s = solve_disk(F, U, n, mode, m, alpha, method=method(), hard=hard)
    total = time.perf_counter() - t0
    ex = np.array([U(*p) for p in s.nodes])
    Z = s.z.reshape(-1, 3)
    return dict(domain=domain, method=label + (", hard BC" if hard else ""), n=n,
                err_u=np.max(np.abs(Z[:, 0] - ex[:, 0])),
                err_grad=np.max(np.abs(Z[:, 1:] - ex[:, 1:])),
                rows=s.shape[0], unknowns=s.shape[1], nnz=s.nnz,
                factor_nnz=s.info.get("nnz_LU", np.nan),
                t_rows=s.times["rows"], t_solve=s.times["solve"], t_total=total,
                peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


def run_isolated(*args, **kw):
    """run() in a fresh process, so its memory is released and its peak is its own."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(run, *args, **kw).result()


def main():
    fields = ["part", "domain", "method", "n", "err_u", "dense_err_u", "err_grad", "rows",
              "unknowns", "nnz", "factor_nnz", "t_rows", "t_solve", "t_total", "peak_GB"]
    out_csv = open(ROOT / "results" / "e4_sparse2d.csv", "w", newline="")
    wr = csv.DictWriter(out_csv, fieldnames=fields)
    wr.writeheader()
    log = open(ROOT / "results" / "e4_sparse2d.log", "w")
    rows = []

    def keep(row):
        rows.append(row)
        wr.writerow(row)
        out_csv.flush()

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"solver: {method()}")
    # A - reproduction of the dense solver runs of the parent repository
    for domain, fname in (("square", "e16_poisson_square.csv"), ("disk", "e17_poisson_disk.csv")):
        ref = [r for r in csv.DictReader(open(SUB / fname)) if r["method"] in LABEL]
        worst = 0.0
        for r in ref:
            out = run_isolated(domain, r["method"], int(r["n"]))
            rel = abs(out["err_u"] - float(r["err_u"])) / float(r["err_u"])
            worst = max(worst, rel)
            keep(dict(out, part="A", dense_err_u=float(r["err_u"])))
            say(f"A {domain:6s} {r['method']:22s} n={r['n']:>3s}: sparse {out['err_u']:.4e}  "
                f"dense {float(r['err_u']):.4e}  rel diff {rel:.1e}  [{out['t_total']:.1f} s]")
        say(f"A {domain}: worst relative difference of the nodal error vs dense: {worst:.1e}")
    # B - scaling
    cases = [("square", "hermite m=4", (65, 97, 101)), ("square", "embedded m=6", (65, 97, 101)),
             ("disk", "hermite m=4", (73, 97)), ("disk", "embedded m=6", (73, 97))]
    for domain, label, ns in cases:
        for n in ns:
            out = run_isolated(domain, label, n)
            keep(dict(out, part="B", dense_err_u=np.nan))
            say(f"B {domain:6s} {label:13s} n={n:3d}: err {out['err_u']:.3e} grad "
                f"{out['err_grad']:.3e} | {out['rows']} x {out['unknowns']}, nnz "
                f"{out['nnz'] / 1e6:.1f}M, factor {out['factor_nnz'] / 1e6:.1f}M | assembly "
                f"{out['t_rows']:.0f} s, solve {out['t_solve']:.0f} s, total "
                f"{out['t_total']:.0f} s | peak {out['peak_GB']:.1f} GB")
    # C - hard boundary constraints on the disk
    for label in ("hermite m=4", "hermite m=6", "embedded m=4", "embedded m=6"):
        for n in (13, 25, 49):
            soft = [r for r in rows if r["part"] == "A" and r["domain"] == "disk"
                    and r["method"] == label and r["n"] == n][0]
            out = run_isolated("disk", label, n, hard=True)
            keep(dict(out, part="C", dense_err_u=np.nan))
            say(f"C disk {label:13s} n={n:3d}: hard BC {out['err_u']:.3e}  "
                f"least-squares BC {soft['err_u']:.3e}")
    out_csv.close()
    log.close()


if __name__ == "__main__":
    main()
