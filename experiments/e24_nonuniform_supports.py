"""E24 - the paper's supports on non-uniform meshes.

E15 showed that the smallest support of Table 7.1 (embedded m = 4, c = 1.25) is erratic on
graded meshes while c = 1.5 converges cleanly.  For every (variant, m = 4..6) and c =
paper_c + {0, 0.25, 0.5}: fitted order and error at n = 129 on uniform, graded (a = 0.6, 0.8)
and jittered (+-0.3h, 8 seeds) meshes, Robin problem.  delta = c * (largest spacing).

Writes results/e24_nonuniform_supports.{csv,log}.  Run:  python3 -m experiments.e24_nonuniform_supports
"""
import csv
import warnings
from pathlib import Path

import numpy as np

from experiments.e15_nonuniform_meshes import mesh
from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_robin
from swimls_bvp.supports import paper_c

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def fit(mode, m, c, kind, seed, P):
    ns = [9, 17, 33, 65] if m == 6 else [17, 33, 65, 129]
    hs, es = [], []
    for n in ns:
        x = mesh(kind, n, seed)
        s = solve_swimls(P, x, mode, m, 4 if mode == "embedded" else 2, c)
        hs.append(np.max(np.diff(x)))
        es.append(np.max(np.abs(s.y - P.exact(x)[0])))
    o = np.polyfit(np.log(hs[1:]), np.log(es[1:]), 1)[0]
    worst = max(np.log2(es[i] / es[i + 1]) for i in range(len(es) - 1))
    best = min(np.log2(es[i] / es[i + 1]) for i in range(len(es) - 1))
    return o, es[-1], best, worst


def main():
    P = problem_robin()
    rows = []
    print("fitted order / error at the finest n / [min, max] of consecutive orders")
    for mode in ("hermite", "embedded"):
        for m in (4, 5, 6):
            for dc in (0.0, 0.25, 0.5):
                c = paper_c(mode, m) + dc
                line = []
                for kind in ("uniform", "graded-0.6", "graded-0.8"):
                    o, e, lo, hi = fit(mode, m, c, kind, 0, P)
                    rows.append(dict(mode=mode, m=m, c=c, mesh=kind, seed=0, order=o, err=e,
                                     min_step_order=lo, max_step_order=hi))
                    line.append(f"{kind} {o:4.2f}/{e:.0e}/[{lo:4.1f},{hi:4.1f}]")
                js = [fit(mode, m, c, "jitter", sd, P) for sd in range(8)]
                for sd, (o, e, lo, hi) in enumerate(js):
                    rows.append(dict(mode=mode, m=m, c=c, mesh="jitter", seed=sd, order=o, err=e,
                                     min_step_order=lo, max_step_order=hi))
                jo = np.array([v[0] for v in js])
                line.append(f"jitter {np.median(jo):4.2f} [{jo.min():4.2f}, {jo.max():4.2f}]")
                print(f"  {mode:8s} m={m} c={c:4.2f}: " + " | ".join(line), flush=True)
    with open(ROOT / "results" / "e24_nonuniform_supports.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
