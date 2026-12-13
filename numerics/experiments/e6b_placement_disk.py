"""E6b - sensitivity of the disk results to where the collocation points sit.

The disk solver collocates Delta u = f on a cloud of spacing h / oversample (cell-centred,
so oversample = 2 puts the points at h/4 offsets from the grid nodes, oversample = 3 at h/6,
h/2, 5h/6).  Each weight - Gaussian (c = 0.875, cutoff 1e-8), circular bump + rule (2.0h) and
tensor bump + rule (2.25h, boundary-crossing test against the box [-1, 1]^2) - is run on both
clouds, + PDE m = 6, hard boundary constraints, n = 49 and 73.  Reported: max nodal error, the
radius where it occurs, the max error away from the boundary (r < 0.8), rows, nonzeros per row,
time (single run each; the comparison is about accuracy).

Writes results/e6b_placement_disk.{csv,log}.  Run from the repo root:
    python3 -m experiments.e6b_placement_disk
"""
import csv
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.sparse2d import solve_disk
from experiments.e4_sparse2d import F, U

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {"Gaussian c=0.875": dict(c_delta=0.875, cutoff=1e-8),
           "circular bump 2.0h + rule": dict(c_delta=2.0, cutoff=1e-16, weight="bump", adapt={}),
           "tensor bump 2.25h + rule": dict(c_delta=2.25, cutoff=1e-16, weight="bump-tensor",
                                            adapt=dict(box=(-1.0, 1.0)))}
CLOUDS = {"h/2": 2, "h/3": 3}
NS = (49, 73)
FIELDS = ["n", "weight", "cloud", "err", "r_err", "err_interior", "rows", "unknowns",
          "nnz_per_row", "t_total"]


def run(n, weight, os_):
    t0 = time.perf_counter()
    s = solve_disk(F, U, n, "embedded", 6, method="cholmod", hard=True, oversample=os_,
                   **WEIGHTS[weight])
    total = time.perf_counter() - t0
    ex = np.array([U(*p)[0] for p in s.nodes])
    e = np.abs(s.z[0::3] - ex)
    r = np.hypot(*s.nodes.T)
    return dict(err=e.max(), r_err=r[e.argmax()], err_interior=e[r < 0.8].max(),
                rows=s.shape[0], unknowns=s.shape[1], nnz_per_row=s.nnz / s.shape[0],
                t_total=total)


def main():
    fo = open(ROOT / "results" / "e6b_placement_disk.csv", "w", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS)
    wr.writeheader()
    log = open(ROOT / "results" / "e6b_placement_disk.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    res = {}
    for n in NS:
        for weight in WEIGHTS:
            for cloud, os_ in CLOUDS.items():
                with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
                    r = ex.submit(run, n, weight, os_).result()
                r.update(n=n, weight=weight, cloud=cloud)
                wr.writerow(r)
                fo.flush()
                res[n, weight, cloud] = r
                say(f"n={n:3d} {weight:26s} cloud {cloud}: err {r['err']:.2e} at r={r['r_err']:.3f}"
                    f"  (r<0.8: {r['err_interior']:.2e})  rows {r['rows']:6d}  nnz/row "
                    f"{r['nnz_per_row']:5.1f}  {r['t_total']:6.1f} s")
    say("\n== Spread over the two clouds (max / min error) ==")
    for n in NS:
        for weight in WEIGHTS:
            e = [res[n, weight, c]["err"] for c in CLOUDS]
            say(f"n={n:3d} {weight:26s} h/2 {e[0]:.2e}  h/3 {e[1]:.2e}  spread "
                f"{max(e) / min(e):5.1f}x")
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
