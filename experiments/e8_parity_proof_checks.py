"""E8 - numerical checks of every ingredient of the parity theorem.

Unit-grid reference functions (nodes j = -N..N, h = 1, delta = c):
  kappa(s) = [I((. - s)^(m+1))]''(s)      leading u'' error kernel      parity (-1)^(m+1)
  psi(s)   = I(values 0, slopes 1)(s)      odd pattern O = psi''        odd
  chi(s)   = I(0, 0, second derivs 1)(s)   embedded variant only; even pattern E = 1 - chi''
           (E = 1 for the y, y' variant)
Checks
  (a) periodicity and parities of kappa, psi'', E;
  (b) discrete stability: |A^-1| entries (nodal values <- collocation rows) are O(h);
  (c) the predicted leading nodal error  y_h(x_i) - y(x_i) = -h^(m-1) beta v(x_i) + O(h^m),
      beta from  kappa(s_k) = beta E(s_k) + c O(s_k)  (k = 1, 2),  L v = p y^(m+1)/(m+1)!
      with homogeneous BCs; beta = 0 for even m at symmetric points.

Run from the repo root:  python3 -m experiments.e8_parity_proof_checks
"""
import csv
from pathlib import Path

import numpy as np
import sympy as sp

from swimls_bvp.supports import DEFAULT_WEIGHT, paper_c
from swimls_bvp.bvp import BVP, collocation_points, solve_osc, solve_swimls
from swimls_bvp.problems import _x, problem_robin
from swimls_bvp.swimls1d import SWIMLS1D

ROOT = Path(__file__).resolve().parents[1]
C_DELTA = None          # the paper's default: bump weight, supports.paper_c
N_REF = 20
VARIANTS = {"hermite": ((0, 1), 2), "embedded": ((0, 1, 2), 4)}


# --------------------------------------------------------------------------- #
# unit-grid reference functions
# --------------------------------------------------------------------------- #
def unit_operator(mode, m):
    orders, alpha = VARIANTS[mode]
    nodes = np.arange(-N_REF, N_REF + 1, dtype=float)
    return (SWIMLS1D(nodes, orders, m, alpha, paper_c(mode, m), weight=DEFAULT_WEIGHT),
            nodes, orders)


def data_of(op, nodes, orders, derivs):
    """Data vector from a list of callables derivs[r](t)."""
    return np.array([derivs[r](t) for t in nodes for r in orders])


def kappa(mode, m, s):
    op, nodes, orders = unit_operator(mode, m)
    k = m + 1
    out = []
    for si in np.atleast_1d(s):
        der = [lambda t, r=r: (np.prod(range(k - r + 1, k + 1)) if r else 1.0) * (t - si) ** (k - r)
               for r in range(3)]
        out.append(op.evaluate([si], data_of(op, nodes, orders, der))[2][0])
    return np.array(out)


def odd_pattern(mode, m, s):
    """O(s) = psi''(s), psi = I(values 0, slopes 1)."""
    op, nodes, orders = unit_operator(mode, m)
    der = [lambda t: 0.0 * t, lambda t: 1.0 + 0.0 * t, lambda t: 0.0 * t]
    return op.evaluate(np.atleast_1d(s), data_of(op, nodes, orders, der))[2]


def even_pattern(mode, m, s):
    """E(s) = 1 (hermite) or 1 - chi''(s), chi = I(0, 0, second derivatives 1) (embedded)."""
    s = np.atleast_1d(s)
    if mode == "hermite":
        return np.ones_like(s)
    op, nodes, orders = unit_operator(mode, m)
    der = [lambda t: 0.0 * t, lambda t: 0.0 * t, lambda t: 1.0 + 0.0 * t]
    return 1.0 - op.evaluate(s, data_of(op, nodes, orders, der))[2]


def beta_c(mode, m, pts):
    K = kappa(mode, m, pts)
    M = np.column_stack([even_pattern(mode, m, pts), odd_pattern(mode, m, pts)])
    return np.linalg.solve(M, K)


# --------------------------------------------------------------------------- #
# (c) predicted leading error
# --------------------------------------------------------------------------- #
def v_solution(m):
    """v with L v = p y^(m+1)/(m+1)!, homogeneous Robin BCs, on a fine OSC grid."""
    y = sp.exp(_x) * sp.sin(3 * _x)
    p_e, q_e, r_e = 1 + _x, _x, sp.Integer(-2)
    g = sp.lambdify(_x, p_e * sp.diff(y, _x, m + 1) / sp.factorial(m + 1), "numpy")
    P = problem_robin()
    Q = BVP(P.p, P.q, P.r, lambda t: float(g(t)), 0.0, 1.0, (1, -1, 0.0), (1, 1, 0.0))
    xf = np.linspace(0, 1, 2049)
    sol = solve_osc(Q, xf)
    return lambda t: np.interp(t, xf, sol.y)


def main():
    rows = []
    s_grid = np.linspace(0.05, 0.95, 19)
    print("(a) parities on the unit grid (max relative defect; 0 = exact symmetry)")
    for mode in VARIANTS:
        for m in (3, 4, 5, 6):
            K, K1 = kappa(mode, m, s_grid), kappa(mode, m, 1 - s_grid)
            sign = (-1) ** (m + 1)
            O, O1 = odd_pattern(mode, m, s_grid), odd_pattern(mode, m, 1 - s_grid)
            E, E1 = even_pattern(mode, m, s_grid), even_pattern(mode, m, 1 - s_grid)
            Kp = kappa(mode, m, s_grid[:5] + 1.0)
            d_k = np.max(np.abs(K1 - sign * K)) / np.max(np.abs(K))
            d_o = np.max(np.abs(O1 + O)) / np.max(np.abs(O))
            d_e = np.max(np.abs(E1 - E)) / np.max(np.abs(E))
            d_p = np.max(np.abs(Kp - K[:5])) / np.max(np.abs(K))
            print(f"  {mode:8s} m={m}  kappa(1-s) = {sign:+d} kappa(s): {d_k:.1e}   "
                  f"O odd: {d_o:.1e}   E even: {d_e:.1e}   kappa 1-periodic: {d_p:.1e}")
            rows.append(dict(check="parity", mode=mode, m=m, kappa=d_k, odd=d_o, even=d_e,
                             periodic=d_p))

    print("(b) discrete stability: max |A^-1| (nodal values <- collocation rows) / h")
    P = problem_robin()
    for mode, m in (("hermite", 4), ("hermite", 5), ("embedded", 6)):
        line = []
        for n in (17, 33, 65, 129):
            x = np.linspace(0, 1, n)
            h = 1 / (n - 1)
            sol = solve_swimls(P, x, mode, m, VARIANTS[mode][1], C_DELTA)
            A = sol.matrix
            Ainv = np.linalg.inv(A)
            val = np.max(np.abs(Ainv[0::2, 2:])) / h
            line.append(val)
            rows.append(dict(check="stability", mode=mode, m=m, n=n, value=val))
        print(f"  {mode:8s} m={m}: " + "  ".join(f"{v:.2f}" for v in line))

    print("(c) predicted leading nodal error  -h^(m-1) beta v(x_i)  vs measured")
    point_sets = {"symmetric (1/3, 2/3)": np.array([1 / 3, 2 / 3]),
                  "Gauss": np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]),
                  "asymmetric (0.15, 0.55)": np.array([0.15, 0.55])}
    for mode in VARIANTS:
        for m in (3, 4, 5, 6):
            v = v_solution(m)
            for plabel, pts in point_sets.items():
                beta, c = beta_c(mode, m, pts)
                parts = []
                for n in (33, 65, 129):
                    x = np.linspace(0, 1, n)
                    h = 1 / (n - 1)
                    sol = solve_swimls(P, x, mode, m, VARIANTS[mode][1], C_DELTA,
                                       per_interval=2, kind=pts)
                    err = sol.y - P.exact(x)[0]
                    pred = -h ** (m - 1) * beta * v(x)
                    rel = np.max(np.abs(err - pred)) / max(np.max(np.abs(err)), 1e-300)
                    parts.append((np.max(np.abs(err)) / h ** (m - 1), rel))
                    rows.append(dict(check="leading", mode=mode, m=m, points=plabel, n=n,
                                     beta=beta, err_over_hm1=parts[-1][0], rel_mismatch=rel))
                print(f"  {mode:8s} m={m} {plabel:24s} beta={beta:+.3e}  "
                      "max|err|/h^(m-1): " + " ".join(f"{a:.2e}" for a, _ in parts)
                      + "   |err - pred|/|err|: " + " ".join(f"{b:.2f}" for _, b in parts),
                      flush=True)
    with open(ROOT / "results" / "e8_parity_proof_checks.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
