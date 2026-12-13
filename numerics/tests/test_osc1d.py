"""OSC of degree r: r = 3 equals swimls_bvp.bvp.solve_osc, cubic exact, orders r + 1 and 2r - 2."""
import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.osc1d import solve_osc
from swimls_bvp.bvp import solve_osc as solve_osc_ref
from experiments.e1_galerkin_quadrature import errors, problems


def main():
    probs = {p[0]: p[1] for p in problems()}
    x = np.linspace(0.0, 1.0, 33)
    d = np.abs(solve_osc(probs["robin"], x, 3).z - solve_osc_ref(probs["robin"], x).z).max()
    assert d < 1e-12, d
    for r in (3, 4, 5):
        e = errors(solve_osc(probs["cubic"], np.linspace(0, 1, 17), r), probs["cubic"])
        assert e["err_L2"] < 1e-13, (r, e)
    for r in (4, 5):
        e = [errors(solve_osc(probs["robin"], np.linspace(0, 1, n), r), probs["robin"])
             for n in (9, 17)]
        oL2 = np.log2(e[0]["err_L2"] / e[1]["err_L2"])
        onode = np.log2(e[0]["err_nodes"] / e[1]["err_nodes"])
        assert oL2 > r + 0.5 and onode > 2 * r - 2.5, (r, oL2, onode)
    print("OSC tests passed")


if __name__ == "__main__":
    main()
