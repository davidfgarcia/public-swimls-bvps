"""E1 - variational vs non-variational: where does the Galerkin error come from?

Same trial space (SWIMLS Hermite, unknowns {y_i, y'_i}, alpha = 2, delta = 2h), same
boundary rows.  Compared:
  col          : collocation, 2 Gauss points per interval (bvp.solve_swimls, "hermite")
  weak  G, c   : Galerkin, integrated by parts, G Gauss points per cell
  strong G, c  : Galerkin without integration by parts (weighted residual), same rule
with cells c = "aligned" (node intervals) or "offset" (partition shifted by 0.3h, so no
cell boundary meets a node).

Questions:
  1. Does aligning the cells with the nodes matter?  (The shape functions are real
     analytic for even alpha and Gaussian rho, so the prediction is no.)
  2. Does the weak form converge to the exactly integrated Galerkin solution as G grows,
     and how does that compare with collocation?
  3. Is the low-G error a quadrature-accuracy error or a consistency error?  The strong
     form is consistent for every G; the weak form only if the rule integrates
     (p u' v)' exactly.  The cubic problem (exact solution in the trial space) is the
     patch test.

Writes results/e1_galerkin_quadrature.csv and .log.
Run from the repo root:  python3 -m experiments.e1_galerkin_quadrature
"""
import csv
import time
from pathlib import Path

import numpy as np
import sympy as sp

import quadrature_bvps  # noqa: F401  (puts swimls_bvp on the path)
from swimls_bvp.bvp import solve_swimls
from quadrature_bvps.galerkin import ShapeCache, solve_galerkin
from swimls_bvp.problems import _x, manufactured
from swimls_bvp.swimls1d import SWIMLS1D

ROOT = Path(__file__).resolve().parents[1]
NS = [9, 17, 33, 65, 129]
GS = [2, 3, 4, 6, 8, 12, 16, 24]
DEGREES = [4, 6]
ALPHA, C_DELTA = 2, 2.0


def problems():
    out = []
    p = 1 + _x
    for name, y in [("cubic", 1 + _x - 2 * _x**2 + _x**3),
                    ("robin", sp.exp(_x) * sp.sin(3 * _x))]:
        out.append((name, manufactured(y, p, _x, sp.Integer(-2), 0.0, 1.0,
                                       bc_a=(1, -1), bc_b=(1, 1)),
                    sp.lambdify(_x, sp.diff(p, _x))))
    s = sp.sqrt(sp.Rational(1, 1000))
    y = (sp.exp(-_x / s) + sp.exp(-(1 - _x) / s)) / (1 + sp.exp(-1 / s)) + sp.cos(sp.pi * _x)
    out.append(("layer eps=1e-3", manufactured(y, -s**2, sp.Integer(0), sp.Integer(1), 0.0, 1.0),
                lambda t: 0.0))
    return out


def errors(sol, prob):
    x = sol.nodes
    Y, DY, _ = prob.exact(x)
    Xf = np.concatenate([np.linspace(a, b, 9)[1:-1] for a, b in zip(x[:-1], x[1:])])
    u, u1, _ = sol.evaluate(Xf)
    Ye, DYe, _ = prob.exact(Xf)
    # L2 and H1-seminorm by 8-point Gauss on the node intervals
    s, w = np.polynomial.legendre.leggauss(8)
    half = np.diff(x)[:, None] / 2
    Xq = (x[:-1, None] + half * (s + 1)).ravel()
    Wq = (half * w).ravel()
    uq, u1q, _ = sol.evaluate(Xq)
    Yq, DYq, _ = prob.exact(Xq)
    return dict(err_nodes=np.max(np.abs(sol.y - Y)), err_dnodes=np.max(np.abs(sol.dy - DY)),
                err_u=np.max(np.abs(u - Ye)), err_du=np.max(np.abs(u1 - DYe)),
                err_L2=np.sqrt(Wq @ (uq - Yq) ** 2), err_H1semi=np.sqrt(Wq @ (u1q - DYq) ** 2))


def main():
    probs = problems()
    rows = []
    log = open(ROOT / "results" / "e1_galerkin_quadrature.log", "w")

    def emit(row):
        rows.append(row)
        line = (f"{row['problem']:15s} m={row['m']} n={row['n']:4d} {row['method']:7s} "
                f"G={row['G']:>2} {row['cells']:7s} nodes {row['err_nodes']:.2e} "
                f"u {row['err_u']:.2e} L2 {row['err_L2']:.2e} H1 {row['err_H1semi']:.2e} "
                f"cond {row['cond']:.1e}")
        print(line, flush=True)
        log.write(line + "\n")

    for m in DEGREES:
        for n in NS:
            x = np.linspace(0.0, 1.0, n)
            cache = ShapeCache(SWIMLS1D(x, (0, 1), m, ALPHA, C_DELTA * (x[1] - x[0])))
            for name, prob, dp in probs:
                base = dict(problem=name, m=m, n=n)
                t0 = time.time()
                sol = solve_swimls(prob, x, "hermite", m, ALPHA, C_DELTA, weight="gauss")
                emit(dict(base, method="col", G=2, cells="aligned", cond=sol.cond,
                          seconds=time.time() - t0, **errors(sol, prob)))
                for cells in ("aligned", "offset"):
                    for form in ("weak", "strong"):
                        for G in GS:
                            t0 = time.time()
                            sol = solve_galerkin(prob, x, form, m, ALPHA, C_DELTA, G=G,
                                                 cells=cells, dp=dp, cache=cache)
                            emit(dict(base, method=form, G=G, cells=cells, cond=sol.cond,
                                      seconds=time.time() - t0, **errors(sol, prob)))
    out = ROOT / "results" / "e1_galerkin_quadrature.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    log.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
