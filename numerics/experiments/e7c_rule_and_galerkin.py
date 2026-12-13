"""E7c - does the per-point boundary rule cause E7's G = 4 floor?  (square, + PDE m = 6)

E7 ran the strong form on the collocation trial space with the boundary rule (tensor bump 2.25h,
support enlarged point by point near the boundary) and found G = 4 stalling at ~2.6e-12, 70x
above collocation.  In 1-D (E8) the rule cost the strong form 45-580x.  Here the square system at
G = 4 and G = 2 is run with the rule (2.25h) and without it (a single half-width 3.0h, enough for
the corners), next to collocation without the rule at 3.0h; collocation with the rule at
2.25h is E6's compact run.  Errors only (no timing claims): max nodal error, nonzeros per row.

Writes results/e7c_rule_and_galerkin.log.  Run from the repo root:
    python3 -m experiments.e7c_rule_and_galerkin
"""
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.sparse2d import solve_square
from quadrature_bvps.strong2d import solve_square_strong
from experiments.e4_sparse2d import PROB, U

ROOT = Path(__file__).resolve().parents[1]


def main():
    log = open(ROOT / "results" / "e7c_rule_and_galerkin.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    cases = (("strong G=4, rule 2.25h", dict(G=4, c_delta=2.25, adapt=dict(rows=1.5, cond=1e8))),
             ("strong G=4, no rule 3.0h", dict(G=4, c_delta=3.0, adapt=None)),
             ("strong G=2, no rule 3.0h", dict(G=2, c_delta=3.0, adapt=None)))
    for n in (25, 33, 49, 65):
        for lab, kw in cases:
            s = solve_square_strong(PROB, n, "embedded", 6, cutoff=1e-16, weight="bump-tensor",
                                    system="square", **kw)
            ex = np.array([U(*p)[0] for p in s.nodes])
            say(f"n={n:3d} {lab:26s} err {np.abs(s.z[0::3] - ex).max():.2e}  nnz/row "
                f"{s.nnz / s.shape[0]:.0f}")
        c = solve_square(PROB, n, "embedded", 6, c_delta=3.0, cutoff=1e-16, weight="bump-tensor",
                         method="cholmod")
        say(f"n={n:3d} {'collocation, no rule 3.0h':26s} err {np.abs(c.z[0::3] - ex).max():.2e}  "
            f"nnz/row {c.nnz / c.shape[0]:.0f}")
        c = solve_square(PROB, n, "embedded", 6, c_delta=2.25, cutoff=1e-16, weight="bump-tensor",
                         method="cholmod", adapt=dict(rows=1.5, cond=1e8))
        say(f"n={n:3d} {'collocation, rule 2.25h':26s} err {np.abs(c.z[0::3] - ex).max():.2e}  "
            f"nnz/row {c.nnz / c.shape[0]:.0f}")
    log.close()


if __name__ == "__main__":
    main()
