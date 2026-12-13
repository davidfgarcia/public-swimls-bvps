"""E6c - why the circular bump is sensitive to where the collocation points sit, and the tensor
bump is not.

Part A - local consistency.  Interior of a uniform grid (n = 33, cell [16h, 17h]^2), + PDE
m = 6 data {u, ux, uy, Lap u} of the E4 solution: the Laplacian collocation row at a point
with offset (ox, oy) h in the cell (23 x 23 offsets), applied to the exact nodal data, minus
Lap u there.  The weights as the solver uses them (bumps with the boundary rule).  Logged per
weight: the spread of this consistency error over the offsets, its values at the offsets of
the h/2 cloud (1/4, 3/4) and the h/3 cloud (1/6, 1/2, 5/6), how often the rule had to grow the
support, cond G and the local rows; and the error grouped by the number of nodes inside the
support.

Part B - the disk with a larger circular support.  + PDE m = 6, n = 49, hard boundary
constraints, circular bump + rule at 2.0h, 2.5h, 3.0h on the h/2 and h/3 clouds (as E6b).

Writes results/e6c_offsets.log.  Run from the repo root:  python3 -m experiments.e6c_offsets
"""
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.rows2d import RowEval2D
from quadrature_bvps.sparse2d import solve_disk
from experiments.e4_sparse2d import F, U as U3
from swimls_bvp.swimls2d import SWIMLS2D

ROOT = Path(__file__).resolve().parents[1]
U = lambda x, y: (*U3(x, y), F(x, y))                              # u, ux, uy, Lap u
WEIGHTS = {"Gaussian c=0.875": ("gauss", 0.875, 1e-8, None),
           "circular bump 2.0h + rule": ("bump", 2.0, 1e-16, dict(rows=1.5, cond=1e8)),
           "tensor bump 2.25h + rule": ("bump-tensor", 2.25, 1e-16, dict(rows=1.5, cond=1e8))}
SHAPE = {"bump": "disc", "bump-tensor": "box"}


def part_a(say):
    n = 33
    t = np.linspace(0, 1, n)
    h = t[1] - t[0]
    X, Y = np.meshgrid(t, t, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    offs = np.arange(1, 24) / 24.0
    base = np.array([t[16], t[16]])
    k = np.arange(-6, 7)
    for name, (w, c, cut, ad) in WEIGHTS.items():
        op = SWIMLS2D(nodes, ("u", "dx", "dy", "lap"), 6, 4, c * h, cut)
        st = []
        ev = RowEval2D(op, stats=st, weight=w, adapt=ad)
        D = np.array([U(*nodes[j])[s] for j, s in zip(op.row_node, op.row_sym)])
        E, G, C, R, N = (np.zeros((len(offs), len(offs))) for _ in range(5))
        for i, ox in enumerate(offs):
            for j, oy in enumerate(offs):
                x = base + h * np.array([ox, oy])
                keep, rows = ev.rows(x, ("lap",))
                E[i, j] = abs(rows["lap"] @ D[keep] - U(*x)[3])
                s = st[-1]
                C[i, j], R[i, j] = s[2], s[3]
                G[i, j] = max(s[4], s[5]) / (c * h)
                if w in SHAPE:                                     # nodes inside the support
                    dx, dy = np.meshgrid(k - ox, k - oy, indexing="ij")
                    r = (np.hypot(dx, dy) if SHAPE[w] == "disc"
                         else np.maximum(abs(dx), abs(dy))) / (c * G[i, j])
                    N[i, j] = (r < 1).sum()
        at = lambda A, a, b: A[np.argmin(abs(offs - a)), np.argmin(abs(offs - b))]
        q = np.quantile(E, [0, 0.5, 1])
        say(f"{name:26s} consistency error min {q[0]:.1e} median {q[1]:.1e} max {q[2]:.1e} "
            f"(max/median {q[2] / q[1]:.1f}); support grown at {100 * np.mean(G > 1.0001):.1f} % of "
            f"offsets; cond G {C.min():.0e}..{C.max():.0e}; local rows {R.min():.0f}..{R.max():.0f}")
        for a, b, lab in ((.25, .25, "(1/4, 1/4)  h/2 cloud"), (.75, .25, "(3/4, 1/4)  h/2 cloud"),
                          (1 / 6, 1 / 6, "(1/6, 1/6)  h/3 cloud"), (1 / 6, .5, "(1/6, 1/2)  h/3 cloud"),
                          (.5, .5, "(1/2, 1/2)  h/3 cloud")):
            say(f"    {lab:22s} error {at(E, a, b):.1e}  rows {at(R, a, b):.0f}  cond G {at(C, a, b):.0e}")
        if w in SHAPE:
            for cnt in np.unique(N):
                m = N == cnt
                say(f"    {cnt:3.0f} nodes in the support: {m.sum():3d} offsets, median error "
                    f"{np.median(E[m]):.1e}, max {E[m].max():.1e}")


def part_b(say):
    for c in (2.0, 2.5, 3.0):
        e = {}
        for os_ in (2, 3):
            s = solve_disk(F, U3, 49, "embedded", 6, method="cholmod", hard=True, oversample=os_,
                           c_delta=c, cutoff=1e-16, weight="bump", adapt={})
            ex = np.array([U3(*p)[0] for p in s.nodes])
            e[os_] = (np.abs(s.z[0::3] - ex).max(), s.nnz / s.shape[0])
        say(f"disk n=49, circular {c}h + rule: h/2 cloud {e[2][0]:.2e} ({e[2][1]:.0f} nnz/row), "
            f"h/3 cloud {e[3][0]:.2e}; spread {max(e[2][0], e[3][0]) / min(e[2][0], e[3][0]):.1f}x")


def main():
    log = open(ROOT / "results" / "e6c_offsets.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say("== A: interior consistency error of the Laplacian row vs the point's offset in a cell ==")
    part_a(say)
    say("\n== B: disk, circular bump with larger supports, both clouds ==")
    part_b(say)
    log.close()


if __name__ == "__main__":
    main()
