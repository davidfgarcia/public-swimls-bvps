"""swimls3d: the gradient rows are the derivatives of the value row and the Laplacian row the
divergence of the gradient rows (central differences on random data), and both solvers reproduce a quartic (patch test) on the cube and
the ball, Hermite m = 4 and embedded m = 6, with the boundary rule."""
import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.swimls3d import RowEval3D, SWIMLS3D, solve_ball, solve_cube


def quartic(x, y, z):
    return (x ** 4 - 2 * x * y * z + y ** 3 * z + z ** 2 + 1, 4 * x ** 3 - 2 * y * z,
            -2 * x * z + 3 * y ** 2 * z, -2 * x * y + y ** 3 + 2 * z)


def lap_quartic(x, y, z):
    return 12 * x ** 2 + 6 * y * z + 2


def main():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 6)
    nodes = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    for syms, m, a, c in ((("u", "dx", "dy", "dz"), 4, 2, 1.75),
                          (("u", "dx", "dy", "dz", "lap"), 6, 4, 2.25)):
        op = SWIMLS3D(nodes, syms, m, a, c * 0.2)
        ev = RowEval3D(op)
        data = rng.standard_normal(op.R)
        x = np.array([0.47, 0.53, 0.41])

        def u(p):
            keep, R = ev.rows(p, ("u",))
            return R["u"] @ data[keep]
        def grad(p, name):
            keep, R = ev.rows(p, (name,))
            return R[name] @ data[keep]
        keep, R = ev.rows(x, ("u", "dx", "dy", "dz", "lap"))
        lap_fd = 0.0
        for k, name in enumerate(("dx", "dy", "dz")):
            d = np.zeros(3)
            d[k] = 1e-6
            fd = (u(x + d) - u(x - d)) / 2e-6
            assert abs(R[name] @ data[keep] - fd) < 1e-6 * max(1, abs(fd)), (m, name)
            d[k] = 1e-5                                   # central difference of the gradient row
            lap_fd += (grad(x + d, name) - grad(x - d, name)) / 2e-5
        assert abs(R["lap"] @ data[keep] - lap_fd) < 1e-5 * max(1, abs(lap_fd)), (m, "lap")
        print(f"ok  m = {m}: gradient and Laplacian rows match finite differences")
    for mode, m, c in (("hermite", 4, 1.75), ("embedded", 6, 2.25)):
        for name, fn, n in (("cube", solve_cube, 5), ("ball", solve_ball, 7)):
            s = fn(lap_quartic, quartic, n, mode, m, c_delta=c, adapt={})
            err = np.abs(s.u - np.array([quartic(*p)[0] for p in s.nodes])).max()
            assert err < 1e-11, (name, mode, err)
            print(f"ok  {name} {mode} m = {m}: quartic reproduced ({err:.1e})")
    print("all tests passed")


if __name__ == "__main__":
    main()
