"""Sparse weak / VCI Galerkin (sparse1d.solve_weak) against the dense galerkin.solve_galerkin on the same
bump-weighted operator (no boundary rule), m = 4 (c = 2) and m = 6 (c = 4), robin, n = 17, G = 8.
PYTHONPATH=. python3 tests/test_weak_bump.py"""
import numpy as np

import quadrature_bvps  # noqa: F401
import quadrature_bvps.galerkin as gal
import swimls_bvp.swimls1d as S
from quadrature_bvps.sparse1d import solve_weak
from experiments.e1_galerkin_quadrature import problems

name, prob, dp = [p for p in problems() if p[0] == "robin"][0]
orig = S.SWIMLS1D


class Bump(orig):
    def __init__(self, *a, **k):
        k["weight"] = "bump"
        super().__init__(*a, **k)


gal.SWIMLS1D = Bump
x = np.linspace(0, 1, 17)
for m, c in ((4, 2.0), (6, 4.0)):
    for form in ("weak", "vci"):
        sw = solve_weak(prob, dp, x, "hermite", m, c_delta=c, G=8, form=form, vci_degree=m + 3, adapt=False)
        sd = gal.solve_galerkin(prob, x, form, m, 2, c, G=8, dp=dp, vci_degree=m + 3, vci_support_tol=0.0)
        d = np.abs(sw.z - sd.data).max()
        print(m, form, d)
        assert d < 1e-10
print("all tests passed")
