"""E23 - rectangular (least-squares) closures against the index obstruction.

Hermite m = 5 at (0.1, 0.3) has wind det b = -1 (kernel at the right end).  sigma_min of the
collocation matrix (Robin problem, bump weight, paper support) for: no closure, an extra
point (midpoint) in the first interval, an extra point in the last interval; reference: symmetric Gauss points.

Writes results/e23_rectangular_closures.log.  Run:  python3 -m experiments.e23_rectangular_closures
"""
import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_robin

S = (0.1, 0.3)


def kind_for(where):
    def kind(i, N):
        if (where == "first" and i == 0) or (where == "last" and i == N - 1):
            return (S[0], S[1], 0.5)
        return S
    return kind


def main():
    P = problem_robin()
    print("Hermite m=5, points (0.1, 0.3), bump weight: sigma_min(A_N) (least squares: of the "
          "rectangular matrix)")
    G = (0.5 - 0.5 / 3 ** 0.5, 0.5 + 0.5 / 3 ** 0.5)
    for name, kind in (("no closure", S), ("extra point, first interval", kind_for("first")),
                       ("extra point, last interval", kind_for("last")),
                       ("reference: Gauss points", G)):
        vals = []
        for N in (8, 16, 32, 64, 128):
            x = np.linspace(0, 1, N + 1)
            sol = solve_swimls(P, x, "hermite", 5, 2, kind=kind)
            sv = np.linalg.svd(sol.matrix, compute_uv=False)
            vals.append(f"N={N}: {sv[-1]:.1e}")
        print(f"  {name:28s} " + "  ".join(vals), flush=True)


if __name__ == "__main__":
    main()
