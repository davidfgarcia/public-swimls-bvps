"""general2d: a = 1, b = 0, Dirichlet equals sparse2d.solve_square; Robin and -eps Lap u + u = f
converge (max nodal error decreases with n) for both data sets."""
from types import SimpleNamespace

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.general2d import solve_square_general
from quadrature_bvps.sparse2d import solve_square
from experiments.e4_sparse2d import PROB, U, F


def err(s, ex):
    return np.abs(s.z[0::3] - np.array([ex(*p)[0] for p in s.nodes])).max()


def layer(eps):
    r = np.sqrt(eps)
    c = 1 + np.exp(-1 / r)

    def w(t):
        return ((np.exp(-t / r) + np.exp(-(1 - t) / r)) / c,
                (-np.exp(-t / r) + np.exp(-(1 - t) / r)) / (r * c))

    def ex(x, y):
        (wx, dwx), (wy, dwy) = w(x), w(y)
        cx, cy = np.cos(np.pi * x), np.cos(np.pi * y)
        return (wx + wy + cx * cy, dwx - np.pi * np.sin(np.pi * x) * cy,
                dwy - np.pi * cx * np.sin(np.pi * y))
    return SimpleNamespace(a=-eps, b=1.0, bc="dirichlet", exact=ex,
                           f=lambda x, y: (1 + 2 * eps * np.pi ** 2) * np.cos(np.pi * x) * np.cos(np.pi * y))


def main():
    for mode, m, c in (("hermite", 4, 1.75), ("embedded", 6, 2.25)):
        kw = dict(c_delta=c, cutoff=1e-16, weight="bump-tensor", adapt={}, method="cholmod")
        a = solve_square(PROB, 17, mode, m, **kw)
        g = solve_square_general(SimpleNamespace(a=1.0, b=0.0, bc="dirichlet", f=F, exact=U),
                                 17, mode, m, **kw)
        d = np.abs(a.z - g.z).max()
        assert d < 1e-12, (mode, d)
        rob = SimpleNamespace(a=1.0, b=0.0, bc=("robin", 1.0), f=F, exact=U)
        e = [err(solve_square_general(rob, n, mode, m, **kw), U) for n in (9, 17)]
        assert e[1] < e[0] / 4, (mode, "robin", e)
        lay = layer(1e-2)
        e = [err(solve_square_general(lay, n, mode, m, **kw), lay.exact) for n in (9, 17)]
        assert e[1] < e[0] / 4, (mode, "layer", e)
        print(mode, m, "ok; dirichlet diff", d)
    print("general2d tests passed")


if __name__ == "__main__":
    main()
