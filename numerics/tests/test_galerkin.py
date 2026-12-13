"""Checks for the Galerkin solvers.  Run from the repo root:  python3 -m tests.test_galerkin"""
import numpy as np
import sympy as sp

import quadrature_bvps  # noqa: F401
from quadrature_bvps.galerkin import ShapeCache, cell_partition, gauss_rule, solve_galerkin, vci_derivatives
from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import _x, manufactured
from swimls_bvp.swimls1d import SWIMLS1D

P = 1 + _x
DP = sp.lambdify(_x, sp.diff(P, _x))


def robin(y):
    return manufactured(y, P, _x, sp.Integer(-2), 0.0, 1.0, bc_a=(1, -1), bc_b=(1, 1))


def main():
    x = np.linspace(0, 1, 17)
    cache = ShapeCache(SWIMLS1D(x, (0, 1), 4, 2, 2.0 * (x[1] - x[0])))
    cubic = robin(1 + _x - 2 * _x**2 + _x**3)
    Y = cubic.exact(x)[0]

    # strong form: consistent for any rule, so the cubic is reproduced at every G
    for G in (2, 3, 4):
        for cells in ("aligned", "offset"):
            s = solve_galerkin(cubic, x, "strong", G=G, cells=cells, cache=cache)
            assert np.max(np.abs(s.y - Y)) < 1e-9, (G, cells)
    print("ok  strong form reproduces the cubic for every rule")

    # weak form: fails the patch test at low G, passes once integration is accurate
    err = lambda G: np.max(np.abs(solve_galerkin(cubic, x, "weak", G=G, dp=DP, cache=cache).y - Y))
    assert err(2) > 1e-2 and err(24) < 1e-11
    print("ok  weak form fails the patch test at G=2 and passes at G=24")

    # strong form with 2 Gauss points per interval is collocation
    smooth = robin(sp.exp(_x) * sp.sin(3 * _x))
    col = solve_swimls(smooth, x, "hermite", 4, 2, 2.0, weight="gauss")
    s2 = solve_galerkin(smooth, x, "strong", G=2, cache=cache)
    assert np.max(np.abs(col.z - s2.z)) < 1e-10
    print("ok  strong form with G=2 equals collocation")

    # with accurate integration the two forms coincide (both are exact Galerkin)
    w = solve_galerkin(smooth, x, "weak", G=24, dp=DP, cache=cache)
    s = solve_galerkin(smooth, x, "strong", G=24, cache=cache)
    assert np.max(np.abs(w.z - s.z)) < 1e-9
    print("ok  weak and strong forms agree at G=24")

    # VCI: the discrete integration-by-parts identity holds for polynomials of degree <= K
    op = cache.op
    X, Wq = gauss_rule(cell_partition(x), 2)
    P0, P1, _ = cache(X)
    K = 7
    P1t = vci_derivatives(op, X, Wq, P0, P1, K)
    for deg in range(K + 1):
        g, dg = X**deg, (deg * X ** max(deg - 1, 0) if deg else 0 * X)
        bnd = np.zeros(op.R)
        bnd[op.index(len(x) - 1, 0)] += 1.0 ** deg
        bnd[op.index(0, 0)] -= (0.0 ** deg if deg else 1.0)
        corrected = np.max(np.abs((Wq * g) @ P1t + (Wq * dg) @ P0 - bnd))
        plain = np.max(np.abs((Wq * g) @ P1 + (Wq * dg) @ P0 - bnd))
        assert corrected < 1e-9 and plain > 1e4 * corrected, (deg, corrected, plain)
    print("ok  VCI derivatives satisfy the discrete integration-by-parts identity")

    # VCI passes the patch test at the lowest rules, where the plain weak form fails
    for G in (2, 3):
        for K in (4, 7):
            s = solve_galerkin(cubic, x, "vci", G=G, dp=DP, cache=cache, vci_degree=K,
                               vci_support_tol=1e-12)
            assert np.max(np.abs(s.y - Y)) < 1e-10, (G, K)
    print("ok  VCI reproduces the cubic at G = 2 and 3")
    print("all tests passed")


if __name__ == "__main__":
    main()
