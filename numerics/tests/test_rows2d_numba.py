"""The compiled (numba) row evaluator equals the Python one to rounding, and the numba disk
solver reproduces the Python solver.  Run from the repo root:  python3 -m tests.test_rows2d_numba"""
import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.rows2d import RowEval2D
from quadrature_bvps.rows2d_numba import RowEval2DNumba
from quadrature_bvps.sparse2d import solve_disk, solve_square
from swimls_bvp.poisson2d import Poisson2D, disk_nodes
from swimls_bvp.swimls2d import SWIMLS2D

U = lambda x, y: (np.sin(2 * x + 1) * np.cosh(y), 2 * np.cos(2 * x + 1) * np.cosh(y),
                  np.sin(2 * x + 1) * np.sinh(y))
F = lambda x, y: -3 * np.sin(2 * x + 1) * np.cosh(y)
ALL = ("u", "dx", "dy", "lap")


def main():
    nodes, isb, h = disk_nodes(25)
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, (60, 2))
    P = P[np.hypot(*P.T) < 1]
    for syms, a, m, c, wt in ((("u", "dx", "dy"), 2, 4, 1.75, "bump-tensor"),
                              (("u", "dx", "dy", "lap"), 4, 6, 2.25, "bump-tensor"),
                              (("u", "dx", "dy", "lap"), 4, 6, 2.0, "bump")):
        op = SWIMLS2D(nodes, syms, m, a, c * h, 1e-16)
        for ad in (None, dict(rows=1.5, cond=1e8, box=(-1.0, 1.0))):
            if ad is None and wt == "bump":
                continue
            st1, st2 = [], []
            e1, e2 = RowEval2D(op, st1, wt, ad), RowEval2DNumba(op, st2, wt, ad)
            ptr, kk, V = e2.batch(P, ALL)
            for i, p in enumerate(P):
                keep, R = e1.rows(p, ALL)
                assert np.array_equal(keep, kk[ptr[i]:ptr[i + 1]]), (syms, wt, i)
                for nm in ALL:
                    v = V[nm][ptr[i]:ptr[i + 1]]
                    assert np.abs(R[nm] - v).sum() < 1e-11 * np.abs(R[nm]).sum(), (syms, wt, nm)
            assert np.allclose([s[2:] for s in st1], [s[2:] for s in st2], rtol=1e-8)
            # without stats the condition test uses the Frobenius bounds: same rows
            ptr2, kk2, V2 = RowEval2DNumba(op, None, wt, ad).batch(P, ALL)
            assert np.array_equal(ptr, ptr2) and np.array_equal(kk, kk2)
            assert all(np.array_equal(V[nm], V2[nm]) for nm in ALL)
    print("ok  numba rows equal the Python rows to rounding (same supports and kept rows)")

    ad = dict(rows=1.5, cond=1e8, box=(-1.0, 1.0))
    for mode, m, c in (("hermite", 4, 1.75), ("embedded", 6, 2.25)):
        s = [solve_disk(F, U, 13, mode, m, c_delta=c, cutoff=1e-16, method="cholmod",
                        weight="bump-tensor", adapt=ad, hard=True, engine=e)
             for e in ("python", "numba")]
        assert s[0].shape == s[1].shape and s[0].nnz == s[1].nnz
        assert np.max(np.abs(s[0].z - s[1].z)) < 1e-12 * np.max(np.abs(s[0].z)), mode
    prob = Poisson2D(f=F, g=U, exact=U)
    s = [solve_square(prob, 9, "embedded", 6, c_delta=2.25, cutoff=1e-16, method="cholmod",
                      weight="bump-tensor", adapt=dict(rows=1.5, cond=1e8), engine=e)
         for e in ("python", "numba")]
    assert np.max(np.abs(s[0].z - s[1].z)) < 1e-12 * np.max(np.abs(s[0].z))
    print("ok  numba disk and square solvers reproduce the Python ones to rounding")


if __name__ == "__main__":
    main()
