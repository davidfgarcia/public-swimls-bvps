"""E12 - boundary closures that avoid the boundary modes of E10.

Interior collocation points are asymmetric, s = (s1, s2), in every interval; the closures
change only what happens near the ends:
  allsym      : reference - symmetric points (1/3, 2/3) everywhere
  none        : the same pair everywhere (E10 baseline: boundary-mode blow-ups)
  sym-K       : symmetric points (1/3, 2/3) in the first and last K intervals
  mirror      : the pair in the left half, its mirror (1 - s2, 1 - s1) in the right half,
                so the points lean towards the nearer boundary at both ends
  extra       : one extra point (the interval midpoint) in the first and last interval,
                least squares with the BCs as constraints
  extra-3     : the same in the first and last three intervals
  over        : oversampling everywhere, (s1, s2, 1/2) in every interval, least squares
Boundary-layer problem -eps y'' + y = f, eps = 1e-3, every n from 9 to 65 (resonances
in lam = -h^2/eps are sharp, so a doubling sequence can miss them), plus n = 129, 257 to
check that accuracy and order are kept.

Run from the repo root:  python3 -m experiments.e12_boundary_closures
(Gaussian-weight remark of the paper: SWIMLS_WEIGHT=gauss python3 -m experiments.e12_boundary_closures)
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.supports import RESULTS_SUFFIX
from swimls_bvp.problems import problem_layer, problem_robin

ROOT = Path(__file__).resolve().parents[1]
SYM = (1 / 3, 2 / 3)


def closure(name, s):
    s = tuple(s)
    mir = (1 - s[1], 1 - s[0])
    if name == "none":
        return lambda i, N: s
    if name == "allsym":         # reference: symmetric points everywhere
        return lambda i, N: SYM
    if name.startswith("sym-"):
        K = int(name[4:])
        return lambda i, N: SYM if (i < K or i >= N - K) else s
    if name == "mirror":
        return lambda i, N: s if i < N / 2 else mir
    if name == "mirror-in":      # the opposite: points lean away from both boundaries
        return lambda i, N: mir if i < N / 2 else s
    if name == "extra":
        return lambda i, N: tuple(sorted(s + (0.5,))) if (i == 0 or i == N - 1) else s
    if name == "extra-3":
        return lambda i, N: tuple(sorted(s + (0.5,))) if (i < 3 or i >= N - 3) else s
    if name == "over":           # oversampling everywhere: (s1, s2, 1/2) in every interval
        return lambda i, N: tuple(sorted(s + (0.5,)))
    raise ValueError(name)


CONFIGS = [("embedded", 5, 4, (0.15, 0.55)), ("embedded", 4, 4, (0.15, 0.55)),
           ("embedded", 6, 4, (0.15, 0.55)), ("hermite", 5, 2, (0.1, 0.3)),
           ("hermite", 5, 2, (0.15, 0.55))]
CLOSURES = ["allsym", "none", "sym-1", "sym-2", "mirror", "mirror-in", "extra", "extra-3", "over"]


def main():
    rows = []
    layer, robin = problem_layer(1e-3), problem_robin()
    for mode, m, alpha, s in CONFIGS:
        print(f"{mode} m={m} points {s}")
        for cname in CLOSURES:
            kind = closure(cname, s)
            errs, ratios, peaks = [], [], []
            for n in list(range(9, 66)) + [129, 257]:
                x = np.linspace(0, 1, n)
                sol = solve_swimls(layer, x, mode, m, alpha, None, kind=kind)
                e = np.max(np.abs(sol.y - layer.exact(x)[0]))
                K = sol.matrix
                if K.shape[0] == K.shape[1] and n <= 65:
                    sv = np.linalg.svd(K, compute_uv=False)
                    ratio = sv[-1] / sv[0]
                else:
                    ratio = np.nan
                errs.append((n, e))
                ratios.append(ratio)
                rows.append(dict(mode=mode, m=m, s1=s[0], s2=s[1], closure=cname, problem="layer",
                                 n=n, err_nodes=e, sigma_ratio=ratio))
            # smooth problem, to check the order is kept
            er = []
            for n in (33, 65, 129):
                x = np.linspace(0, 1, n)
                sol = solve_swimls(robin, x, mode, m, alpha, None, kind=kind)
                er.append(np.max(np.abs(sol.y - robin.exact(x)[0])))
                rows.append(dict(mode=mode, m=m, s1=s[0], s2=s[1], closure=cname, problem="robin",
                                 n=n, err_nodes=er[-1]))
            e_small = np.array([e for n, e in errs if n <= 65])
            worst_n = [n for n, e in errs if n <= 65][int(np.argmax(e_small))]
            spikes = sum(1 for k in range(1, len(e_small) - 1)
                         if e_small[k] > 5 * max(e_small[k - 1], e_small[k + 1]))
            r = np.array([v for v in ratios if np.isfinite(v)])
            rate = np.log2(er[1] / er[2])
            if cname == "allsym":
                ref = e_small
            worst_ratio = np.max(e_small / ref)
            print(f"  {cname:9s} layer n=9..65: max err {e_small.max():.1e} (n={worst_n}), "
                  f"max ratio to allsym {worst_ratio:8.1f}, "
                  f"spikes {spikes:2d}, min sigma ratio {r.min() if r.size else np.nan:.1e} | "
                  f"n=129: {errs[-2][1]:.1e}, n=257: {errs[-1][1]:.1e} | robin rate 65->129: {rate:.2f}",
                  flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / f"e12_boundary_closures{RESULTS_SUFFIX}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
