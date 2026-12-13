"""E15 - does the even-m extra order survive on non-uniform meshes?

Predictions from the parity theorem (the paper, remark on non-uniform grids):
  * smoothly graded meshes x = X(t), t uniform: every interval is symmetric up to O(h),
    so even m should keep order m;
  * randomly jittered nodes: the symmetry is broken at O(1), each interval gets its own
    beta; if those add up like a random walk, even m should show order ~ m - 1/2;
  * odd m: beta != 0 already at symmetric points, so order m - 1 on every mesh.
Collocation at the 2 Gauss points of each interval (symmetric within the interval).
Smooth Robin problem; order = least-squares slope of log(max nodal error) vs log(max h).

(B) Why jitter does not cost an order: the local beta of one interval with jittered
    neighbours (Hermite variant).  To first order beta = sum_k a_k eps_k in the node
    displacements; translation invariance forces sum_k a_k = 0, so beta is a discrete
    derivative of the displacement field and telescopes.  We compute a_k by finite
    differences, the partial sums of the a_k, the effect of a uniform shift, and the mean
    and rms of beta over random jitter (500 samples, two amplitudes).

Run from the repo root:  python3 -m experiments.e15_nonuniform_meshes
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.supports import DEFAULT_WEIGHT, paper_c, RESULTS_SUFFIX
from swimls_bvp.bvp import solve_osc, solve_swimls
from swimls_bvp.problems import problem_robin

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(8)


def mesh(kind, n, seed=0):
    t = np.linspace(0, 1, n)
    if kind == "uniform":
        return t
    if kind.startswith("graded"):          # X'(t) = 1 + a cos(2 pi t)
        a = float(kind.split("-")[1])
        return t + a / (2 * np.pi) * np.sin(2 * np.pi * t)
    if kind == "jitter":
        rng = np.random.default_rng(1000 * seed + n)
        x = t.copy()
        x[1:-1] += rng.uniform(-0.3, 0.3, n - 2) / (n - 1)
        return x
    raise ValueError(kind)


GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))


def local_beta(m, nodes, i0, alpha=2, c=None, cutoff=1e-32):
    """beta of the interval [nodes[i0], nodes[i0 + 1]] (unit-scaled), Hermite data, Gauss points."""
    from swimls_bvp.swimls1d import SWIMLS1D
    a0, a1 = nodes[i0], nodes[i0 + 1]
    h = a1 - a0
    c = paper_c("hermite", m) if c is None else c
    op = SWIMLS1D(nodes, (0, 1), m, alpha, c, cutoff=cutoff, weight=DEFAULT_WEIGHT)
    K, O = [], []
    for sg in GAUSS:
        s = a0 + sg * h
        k = m + 1
        data = np.array([(t - s) ** k if q == 0 else k * (t - s) ** (k - 1) for t in nodes for q in (0, 1)])
        K.append(op.evaluate([s], data)[2][0] * h ** (2 - (m + 1)))
        O.append(op.evaluate([s], np.array([0.0 if q == 0 else 1.0 for t in nodes for q in (0, 1)]))[2][0] * h)
    return np.linalg.solve(np.column_stack([np.ones(2), O]), np.array(K))[0]


def jitter_beta_analysis(rows):
    print("(B) first-order beta coefficients a_k and the mean of beta under jitter (Hermite)")
    base = np.arange(-25, 27, dtype=float)
    i0 = list(base).index(0.0)
    for m in (4, 6):
        b0 = local_beta(m, base, i0, cutoff=0.0)
        eps = 1e-5
        a = {}
        for k in range(-14, 16):
            x = base.copy()
            x[i0 + k] += eps
            a[k] = (local_beta(m, x, i0, cutoff=0.0) - b0) / eps
        partial = {K: sum(a[k] + a[1 - k] for k in range(1, K + 1)) for K in (2, 5, 8, 11, 15)}
        shift = local_beta(m, base + 1e-3, i0, cutoff=0.0) - b0
        sym = max(abs(a[1 - k] - a[k]) for k in a if (1 - k) in a)
        print(f"  m={m}: max|a_k| {max(abs(v) for v in a.values()):.1f}; partial sums over |k|<=K: "
              + " ".join(f"K={K}: {v:+.3f}" for K, v in partial.items())
              + f"; uniform shift changes beta by {shift:.1e}; max|a_(1-k) - a_k| {sym:.1e}")
        rows.append(dict(part="B", method="hermite", m=m, sum_a=partial[15], shift=shift))
    rng = np.random.default_rng(7)
    small = np.arange(-14, 16, dtype=float)
    j0 = list(small).index(0.0)
    for m in (4, 6):
        for amp in (0.3, 0.15):
            bs = []
            for _ in range(500):
                x = np.sort(small + rng.uniform(-amp, amp, len(small)))
                bs.append(local_beta(m, x, j0))
            bs = np.array(bs)
            se = bs.std() / np.sqrt(len(bs))
            print(f"  m={m} jitter +-{amp}h: mean beta {bs.mean():+.3f} +- {se:.3f} (s.e.), rms {bs.std():.2f}")
            rows.append(dict(part="B", method="hermite", m=m, amp=amp, beta_mean=bs.mean(),
                             beta_se=se, beta_rms=bs.std()))


def order(hs, es):
    return np.polyfit(np.log(hs), np.log(es), 1)[0]


def main():
    P = problem_robin()
    rows = []
    configs = [("osc", None, 3, None), ("hermite", "hermite", 4, 2), ("hermite", "hermite", 5, 2),
               ("hermite", "hermite", 6, 2), ("embedded", "embedded", 4, 4),
               ("embedded", "embedded", 5, 4), ("embedded", "embedded", 6, 4)]
    print("fitted order (nodal error); jitter: median [min, max] over 8 seeds")
    for label, mode, m, alpha in configs:
        # stop before the round-off floor (bump weight: about 1e-11 for m = 6, 1e-10 otherwise)
        ns = [9, 17, 33, 65] if m == 6 else [17, 33, 65, 129]
        res = {}
        for kind in ("uniform", "graded-0.6", "graded-0.8", "jitter"):
            seeds = SEEDS if kind == "jitter" else [0]
            ords = []
            for seed in seeds:
                hs, es = [], []
                for n in ns:
                    x = mesh(kind, n, seed)
                    sol = solve_osc(P, x) if mode is None else \
                        solve_swimls(P, x, mode, m, alpha, None)
                    hs.append(np.max(np.diff(x)))
                    es.append(np.max(np.abs(sol.y - P.exact(x)[0])))
                o = order(hs[1:], es[1:])
                ords.append(o)
                rows.append(dict(method=label, m=m, mesh=kind, seed=seed, order=o,
                                 err_finest=es[-1], h_finest=hs[-1]))
            res[kind] = ords
        j = np.array(res["jitter"])
        print(f"  {label:8s} m={m}: uniform {res['uniform'][0]:5.2f} | graded a=0.6 "
              f"{res['graded-0.6'][0]:5.2f} | graded a=0.8 {res['graded-0.8'][0]:5.2f} | "
              f"jitter {np.median(j):5.2f} [{j.min():5.2f}, {j.max():5.2f}]", flush=True)
    jitter_beta_analysis(rows)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / f"e15_nonuniform_meshes{RESULTS_SUFFIX}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
