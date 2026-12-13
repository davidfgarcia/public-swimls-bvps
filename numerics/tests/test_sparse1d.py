"""Checks for the sparse 1-D solvers.  Run from the repo root:  python3 -m tests.test_sparse1d"""
import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.sparse1d import Local1D, solve_collocation, solve_strong
from swimls_bvp.bvp import _bc_rows, solve_swimls
from swimls_bvp.swimls1d import SWIMLS1D
from experiments.e1_galerkin_quadrature import problems


def main():
    probs = {p[0]: p for p in problems()}
    x = np.linspace(0, 1, 33)
    h = x[1] - x[0]
    for orders, m, a, c in (((0, 1), 4, 2, 1.75), ((0, 1, 2), 6, 4, 2.75)):
        op = SWIMLS1D(x, orders, m, a, c * h, 1e-32, weight="bump")
        ev = Local1D(op)
        for p in np.random.default_rng(0).uniform(0.01, 0.99, 20):
            rows, *loc = ev.phi(p)
            for F, L in zip(op.phi(p), loc):
                v = np.zeros(op.R)
                v[rows] = L
                assert np.abs(v - F).max() <= 1e-14 * np.abs(F).max()
    print("ok  local rows equal hbmls.SWIMLS1D.phi")
    for name in ("robin", "layer eps=1e-3"):
        _, prob, _ = probs[name]
        for mode, m, c in (("embedded", 4, 1.25), ("hermite", 4, 2.75), ("embedded", 6, 2.75)):
            ref = solve_swimls(prob, x, mode, m, 4 if mode == "embedded" else 2, c, weight="bump")
            s = solve_collocation(prob, x, mode, m, c_delta=c, adapt=False)
            assert np.abs(s.z - ref.z).max() < 1e-11, (name, mode, m)
    print("ok  sparse collocation equals solve_swimls (bump weight)")
    _, prob, _ = probs["robin"]
    op = SWIMLS1D(x, (0, 1), 4, 2, 2.75 * h, 1e-32, weight="bump")
    s_, w_ = np.polynomial.legendre.leggauss(4)
    X = (x[:-1, None] + np.diff(x)[:, None] / 2 * (s_[None, :] + 1)).ravel()
    W = (np.diff(x)[:, None] / 2 * w_[None, :]).ravel()
    P = np.array([op.phi(p) for p in X])
    coef = lambda f: np.array([f(p) for p in X])[:, None]
    Lphi = coef(prob.p) * P[:, 2] + coef(prob.q) * P[:, 1] + coef(prob.r) * P[:, 0]
    A = (W[:, None] * P[:, 0]).T @ Lphi
    rhs = (W * coef(prob.f)[:, 0]) @ P[:, 0]
    n = len(x)
    drop = [1 if prob.bc_a[1] != 0 else 0, 2 * n - 1 if prob.bc_b[1] != 0 else 2 * n - 2]
    keep = np.setdiff1d(np.arange(2 * n), drop)
    C, d = _bc_rows(prob, n)
    zref = np.linalg.solve(np.vstack([C, A[keep]]), np.concatenate([d, rhs[keep]]))
    s = solve_strong(prob, x, "hermite", 4, c_delta=2.75, G=4, adapt=False)
    assert np.abs(s.z - zref).max() < 1e-10
    s2 = solve_strong(prob, x, "hermite", 4, c_delta=2.75, G=2, adapt=False)
    s1 = solve_collocation(prob, x, "hermite", 4, c_delta=2.75, adapt=False)
    assert np.abs(s2.z - s1.z).max() < 1e-9 * np.abs(s1.z).max()
    print("ok  sparse strong form equals the dense build; at G = 2 it equals collocation")
    print("all tests passed")


if __name__ == "__main__":
    main()
