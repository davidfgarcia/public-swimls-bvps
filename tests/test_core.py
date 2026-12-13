"""Correctness checks.  Run from the repo root:  python3 -m tests.test_core

1. u(x) agrees with hbmls.SingularMLS from the public-hermite-birkhoff submodule (cross-check
   that keeps this repo consistent with the upstream implementation).
2. u', u'' are the derivatives of u: finite-difference mismatch is O(step^2).
3. float64 u, u', u'' agree with the 60-digit reference away from the nodes.
4. Polynomial reproduction: for an exact solution in P_m, every scheme returns it.
5. With the default (leverage-aware) cutoff, float64 phi'' matches 40-digit phi'' to
   ~1e-13 relative; a weight-only cutoff of 1e-18 was off by ~1e-9 .
6. phi' and phi'' are within 1e-14 (max entry, relative) of the 40-digit values at
   collocation points: the projector form of the derivative formulas.
   The earlier subtraction form gave up to 1.4e-14 (y, y') and 1.2e-13 (y, y', y'').
7. Fourier symbol (see the paper): det S_lam(theta) / ((lam - theta^2) d0) -> 1
   as theta, lam -> 0, for both variants.
"""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "public-hermite-birkhoff" / "code"))

from swimls_bvp.bvp import solve_osc, solve_swimls          # noqa: E402
from swimls_bvp.mpref import evaluate_mp, phi_mp                     # noqa: E402
from swimls_bvp.problems import manufactured, problem_robin  # noqa: E402
from swimls_bvp.swimls1d import SWIMLS1D                     # noqa: E402

F = (lambda t: np.exp(t) * np.sin(3 * t),
     lambda t: np.exp(t) * (np.sin(3 * t) + 3 * np.cos(3 * t)),
     lambda t: np.exp(t) * (-8 * np.sin(3 * t) + 6 * np.cos(3 * t)))
CASES = [((0, 1), 2, 3), ((0, 1), 2, 6), ((0, 1, 2), 4, 4), ((0, 1, 2), 4, 6)]
POINTS = [0.137, 0.5013, 0.93]


def make(orders, alpha, m, n=11):
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    op = SWIMLS1D(x, orders, m, alpha, 2 * h, cutoff=0.0)
    data = np.array([F[r](x[i]) for i in range(n) for r in orders])
    return x, h, op, data


def test_against_hbmls():
    try:
        import hbmls as hb
    except ImportError:
        print("SKIP hbmls cross-check (run: git submodule update --init)")
        return
    for orders, alpha, m in CASES:
        x, h, op, data = make(orders, alpha, m)
        fun = [hb.derivative_1d(x[i], r) for i in range(len(x)) for r in orders]
        ref = hb.SingularMLS(fun, degree=m, alpha=alpha, delta=2 * h, length=2 * h, cutoff=0.0)
        for xx in POINTS:
            u = op.evaluate([xx], data)[0][0]
            assert abs(u - ref([[xx]], data)[0]) < 1e-12, (orders, alpha, m, xx)
    print("ok  u(x) agrees with hbmls.SingularMLS")


def test_derivatives_fd():
    for orders, alpha, m in CASES:
        _, _, op, data = make(orders, alpha, m)
        for xx in POINTS:
            u, u1, u2 = (v[0] for v in op.evaluate([xx], data))
            mism = []
            for e in (1e-3, 1e-4):
                up, u1p, _ = (v[0] for v in op.evaluate([xx + e], data))
                um, u1m, _ = (v[0] for v in op.evaluate([xx - e], data))
                mism.append((abs((up - um) / (2 * e) - u1), abs((u1p - u1m) / (2 * e) - u2)))
            for k in (0, 1):   # O(e^2): tenfold step -> ~hundredfold mismatch
                assert mism[1][k] < 0.02 * mism[0][k] + 1e-9, (orders, m, xx, mism)
    print("ok  u', u'' match finite differences with O(step^2) mismatch")


def test_against_mp():
    for orders, alpha, m in CASES:
        _, _, op, data = make(orders, alpha, m)
        for xx in POINTS:
            a = np.array([v[0] for v in op.evaluate([xx], data)])
            b = np.array(evaluate_mp(op, xx, data))
            assert np.all(np.abs(a - b) <= 1e-9 * np.maximum(1, np.abs(b))), (orders, m, xx, a, b)
    print("ok  float64 evaluator agrees with the 60-digit reference")


def test_polynomial_reproduction():
    x = sp.symbols("x")
    P = manufactured(1 + 2 * x - x**2 + 0.5 * x**3, 1 + x, x, sp.Integer(-2), 0.0, 1.0,
                     bc_a=(1, -1), bc_b=(1, 1))
    nodes = np.linspace(0, 1, 9)
    Y = P.exact(nodes)[0]
    for name, sol in [("osc", solve_osc(P, nodes)),
                      ("hermite m=4", solve_swimls(P, nodes, "hermite", 4, 2)),
                      ("embedded m=4", solve_swimls(P, nodes, "embedded", 4, 4))]:
        assert np.max(np.abs(sol.y - Y)) < 1e-10, name
    print("ok  cubic exact solution reproduced by all schemes")


def test_cutoff_precision():
    n = 65
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    for orders, alpha, m in [((0, 1, 2), 4, 6), ((0, 1, 2), 4, 8)]:
        op = SWIMLS1D(x, orders, m, alpha, 2 * h)          # default cutoff
        for xx in (x[30] + 0.2113 * h, x[1] + 0.7887 * h):
            p2 = op.phi(xx)[2]
            q2 = phi_mp(op, xx)[2]
            rel = np.abs(p2 - q2).sum() / np.abs(q2).sum()
            assert rel < 1e-12, (m, xx, rel)
    print("ok  float64 phi'' within 1e-12 of the 40-digit value with the default cutoff")


def test_derivative_precision():
    n = 65
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    for orders, alpha in (((0, 1), 2), ((0, 1, 2), 4)):
        for m in (4, 6):
            op = SWIMLS1D(x, orders, m, alpha, 2 * h)
            for xx in (x[0] + 0.2113 * h, x[20] + 0.7887 * h, x[45] + 0.2113 * h):
                p, q = op.phi(xx), phi_mp(op, xx)
                for k in (1, 2):
                    rel = np.max(np.abs(p[k] - q[k])) / np.max(np.abs(q[k]))
                    assert rel < 1e-14, (orders, m, xx, k, rel)
    print("ok  float64 phi', phi'' within 1e-14 of the 40-digit values")
def test_symbol_expansion():
    from swimls_bvp.symbol import UnitSymbol
    for mode, m in (("hermite", 4), ("embedded", 5)):
        us = UnitSymbol(mode, m, (0.15, 0.55), weight="gauss")
        E, O = us.patterns()
        d0 = E[0] * O[1] - E[1] * O[0]
        for lam, th in ((0.0, 1e-3), (-1e-4, 1e-3)):
            ratio = np.linalg.det(us.matrix(th, lam)) / ((lam - th * th) * d0)
            assert abs(ratio - 1) < 5e-3, (mode, m, lam, th, ratio)
    print("ok  symbol determinant ~ (lam - theta^2) det[E O] near theta = 0")



def test_swimls2d():
    """2-D evaluator: reproduction of P_m data (u, grad, Hessian), O(step^2) finite-
    difference consistency of grad and Hessian, and agreement of u with hbmls."""
    from swimls_bvp.swimls2d import SWIMLS2D
    rng = np.random.default_rng(5)
    t = np.linspace(0, 1, 7)
    X, Y = np.meshgrid(t, t, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    h = t[1] - t[0]
    for syms, a, m in ((("u", "dx", "dy"), 2, 3), (("u", "dx", "dy", "lap"), 4, 5)):
        op = SWIMLS2D(nodes, syms, m, a, 1.0 * h, 1e-20)
        c = rng.normal(size=op.M)

        def poly(p, dx=0, dy=0):
            tot = 0.0
            for ci, (i, j) in zip(c, op.exps):
                if i >= dx and j >= dy:
                    fx = np.prod(np.arange(i - dx + 1, i + 1)) if dx else 1
                    fy = np.prod(np.arange(j - dy + 1, j + 1)) if dy else 1
                    tot += ci * fx * fy * p[0] ** (i - dx) * p[1] ** (j - dy)
            return tot

        val = {"u": lambda p: poly(p), "dx": lambda p: poly(p, 1, 0), "dy": lambda p: poly(p, 0, 1),
               "lap": lambda p: poly(p, 2, 0) + poly(p, 0, 2)}
        data = np.array([val[s](nodes[k]) for k in range(len(nodes)) for s in syms])
        for p in rng.uniform(0.05, 0.95, (3, 2)):
            u, g, H = (v[0] for v in op.evaluate(p, data))
            assert abs(u - poly(p)) < 1e-11
            assert np.max(np.abs(g - [poly(p, 1, 0), poly(p, 0, 1)])) < 1e-10
            assert np.max(np.abs(H - [poly(p, 2, 0), poly(p, 1, 1), poly(p, 0, 2)])) < 1e-8
        f = {"u": lambda p: np.sin(2 * p[0]) * np.exp(p[1]),
             "dx": lambda p: 2 * np.cos(2 * p[0]) * np.exp(p[1]),
             "dy": lambda p: np.sin(2 * p[0]) * np.exp(p[1]),
             "lap": lambda p: -3 * np.sin(2 * p[0]) * np.exp(p[1])}
        data = np.array([f[s](nodes[k]) for k in range(len(nodes)) for s in syms])
        p = np.array([0.437, 0.561])
        u0, g0, H0 = (v[0] for v in op.evaluate(p, data))
        mism = []
        for e in (1e-3, 1e-4):
            gp = op.evaluate(p + [e, 0], data)
            gm = op.evaluate(p - [e, 0], data)
            mism.append((abs((gp[0][0] - gm[0][0]) / (2 * e) - g0[0]),
                         abs((gp[1][0, 0] - gm[1][0, 0]) / (2 * e) - H0[0])))
        for k in (0, 1):
            assert mism[1][k] < 0.02 * mism[0][k] + 1e-9, (syms, mism)
        try:
            import hbmls as hb
        except ImportError:
            continue
        fun = []
        for q in nodes:
            fun += [{"u": hb.value, "dx": lambda pt: hb.partial(pt, (1, 0)),
                     "dy": lambda pt: hb.partial(pt, (0, 1)), "lap": hb.laplacian}[s](q)
                    for s in syms]
        ref = hb.SingularMLS(fun, degree=m, alpha=a, delta=h, length=h, cutoff=0.0)
        assert abs(ref([p], data)[0] - u0) < 1e-12
    print("ok  2-D evaluator: P_m reproduction, FD consistency, agreement with hbmls")

if __name__ == "__main__":
    test_against_hbmls()
    test_derivatives_fd()
    test_against_mp()
    test_polynomial_reproduction()
    test_cutoff_precision()
    test_derivative_precision()
    test_symbol_expansion()
    test_swimls2d()
    print("all tests passed")


def test_real_axis_crossings():
    """(0.15, 0.55) embedded m=4 resonates at kappa* ~ 0.398 (theta=0); Gauss never."""
    import numpy as np
    from swimls_bvp.symbol import UnitSymbol, real_axis_crossings
    lams = -1.0 / np.logspace(-1, 1, 81)
    cr = real_axis_crossings(UnitSymbol("embedded", 4, (0.15, 0.55), weight="gauss"), lams)
    k0 = [-1 / l for t, l in cr if t == 0.0]
    assert any(abs(k - 0.3977) < 2e-3 for k in k0)
    g = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    assert real_axis_crossings(UnitSymbol("embedded", 4, g, weight="gauss"), lams) == []


def test_finite_factorization():
    """A = diag(I, B') D exactly; B' independent of BCs; index obstruction."""
    import numpy as np
    from swimls_bvp.finite import finite_matrix, factor, winding_det_B
    from swimls_bvp.symbol import UnitSymbol
    g = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    N = 24
    A = finite_matrix("embedded", 4, g, N)
    B, res = factor(A, N)
    A2 = finite_matrix("embedded", 4, g, N, bc=("dirichlet", "neumann"))
    B2, _ = factor(A2, N, bc=("dirichlet", "neumann"))
    assert res < 1e-12 and np.max(np.abs(B[2:, 2:] - B2[2:, 2:])) < 1e-10
    assert np.max(np.abs(B[2:, :2])) < 1e-12
    assert winding_det_B(UnitSymbol("embedded", 4, g, weight="gauss"), 512)[0] == 0
    assert winding_det_B(UnitSymbol("hermite", 5, (0.1, 0.3), weight="gauss"), 512)[0] == -1
    # det b nearly vanishes: the winding number is flagged, not returned
    assert winding_det_B(UnitSymbol("hermite", 4, (1 / 3, 2 / 3), c_delta=1.75, J=10, weight="bump"), 512)[0] is None


def test_paper_supports_end_count():
    """The end count predicts the first working c; the paper table meets it."""
    from swimls_bvp.supports import PAPER_C, end_count_ok, end_count_c
    for (mode, m), c in PAPER_C.items():
        assert end_count_ok(mode, m, c)
    assert end_count_c("hermite", 4) == 2.0 and end_count_c("embedded", 6) == 2.0
    assert not end_count_ok("hermite", 4, 1.75) and not end_count_ok("embedded", 6, 1.75)
    P = problem_robin()
    x = np.linspace(0, 1, 65)
    for mode, m, a in (("hermite", 4, 2), ("embedded", 6, 4)):
        s = solve_swimls(P, x, mode, m, a)                       # bump, paper_c
        assert np.max(np.abs(s.y - P.exact(x)[0])) < 1e-7
        assert (np.abs(s.matrix[2:]) > 0).sum(axis=1).max() <= 12
