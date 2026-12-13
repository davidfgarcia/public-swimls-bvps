"""Checks for the sparse 2-D solvers.  Run from the repo root:  python3 -m tests.test_sparse2d"""
import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.rows2d import RowEval2D
from quadrature_bvps.sparse2d import solve_disk, solve_square
from swimls_bvp.poisson2d import Poisson2D, solve_swimls_poisson, solve_swimls_poisson_disk
from swimls_bvp.swimls2d import SWIMLS2D

U = lambda x, y: (np.sin(2 * x + 1) * np.cosh(y), 2 * np.cos(2 * x + 1) * np.cosh(y),
                  np.sin(2 * x + 1) * np.sinh(y))
F = lambda x, y: -3 * np.sin(2 * x + 1) * np.cosh(y)


def have_cholmod():
    try:
        from sksparse.cholmod import cho_factor  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 13)
    X, Y = np.meshgrid(t, t, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    h = t[1] - t[0]
    for syms, a, m in ((("u", "dx", "dy"), 2, 4), (("u", "dx", "dy", "lap"), 4, 6)):
        op = SWIMLS2D(nodes, syms, m, a, h, 1e-20)
        ev = RowEval2D(op)
        for p in rng.uniform(0.02, 0.98, (4, 2)):
            P0, P1, P2 = op.phi(p)
            keep, R = ev.rows(p, ("u", "dx", "dy", "lap"))
            ref = {"u": P0, "dx": P1[0], "dy": P1[1], "lap": P2[0] + P2[2]}
            for k, v in R.items():
                full = np.zeros(op.R)
                full[keep] = v
                assert np.abs(full - ref[k]).sum() < 1e-13 * np.abs(ref[k]).sum(), (syms, k)
    print("ok  row-mode rows equal the full evaluator's to rounding")

    # bump weights: the Laplacian row equals second differences of the value row (O(e^2))
    fn = lambda x, y: (np.exp(x) * np.sin(3 * y), np.exp(x) * np.sin(3 * y),
                       3 * np.exp(x) * np.cos(3 * y), -8 * np.exp(x) * np.sin(3 * y))
    idx = {"u": 0, "dx": 1, "dy": 2, "lap": 3}
    for syms, a, m in ((("u", "dx", "dy"), 2, 4), (("u", "dx", "dy", "lap"), 4, 6)):
        for wt, c in (("bump", 3.0), ("bump-tensor", 2.5)):
            op = SWIMLS2D(nodes, syms, m, a, c * h, 1e-16)
            ev = RowEval2D(op, weight=wt)
            D = np.array([fn(*nodes[j])[idx[syms[s]]] for j, s in zip(op.row_node, op.row_sym)])

            def val(p, name):
                keep, R = ev.rows(p, (name,))
                return R[name] @ D[keep]
            p = np.array([0.437, 0.611])
            mis = []
            for e in (1e-3, 5e-4):
                fd = sum(val(p + e * np.eye(2)[k], "u") - 2 * val(p, "u")
                         + val(p - e * np.eye(2)[k], "u") for k in range(2)) / e ** 2
                mis.append(abs(val(p, "lap") - fd))
            assert 3.0 < mis[0] / mis[1] < 5.0 and mis[1] < 1e-4 * abs(fd), (wt, syms, mis)
    print("ok  bump-weight Laplacian rows match second differences (circular and tensor)")

    methods = ["csne", "augmented"] + (["cholmod"] if have_cholmod() else [])
    P = Poisson2D(f=F, g=U, exact=U)
    for mode, m in (("hermite", 4), ("embedded", 6)):
        d = solve_swimls_poisson(P, 9, mode, m)
        for meth in methods:
            s = solve_square(P, 9, mode, m, method=meth)
            assert np.max(np.abs(s.z - d.z)) < 1e-11, (mode, meth)
        d = solve_swimls_poisson_disk(F, U, 7, mode, m)
        for meth in methods:
            s = solve_disk(F, U, 7, mode, m, method=meth)
            assert np.max(np.abs(s.z - d.z)) < 1e-11, (mode, meth, "disk")
    print(f"ok  sparse solvers ({', '.join(methods)}) reproduce the dense solutions "
          "on the square and the disk")
    if not have_cholmod():
        print("SKIP cholmod (install SuiteSparse and scikit-sparse to test it)")
    print("all tests passed")


if __name__ == "__main__":
    main()
