"""E10 - Fourier-symbol stability of SWIMLS collocation and the embedded instability.

Stability margin  M(lam) = min_theta |det S_lam(theta)| / (theta^2 + |lam|)  of the
infinite-grid symbol (swimls_bvp/symbol.py).  M > 0 is the criterion of Theorem A2 in
the paper; near theta = 0, det S ~ (lam - theta^2) det[E O].

(A) M at lam -> 0 for all configurations used in steps 1-3 (asymptotic stability, A2).
(B) M(lam) for the configurations that blew up on the boundary-layer problem
    -eps y'' + y = f (lam = -h^2/eps): is M ~ 0 at the lam of the bad grids?
(C) Scan of point pairs (s1, s2) at the lam of n = 17: predicted margin vs the error of
    the actual layer solve.
(D) Where do the blow-ups live?  Location of the maximum error and of the right singular
    vector of the smallest singular value, for a point pair and its mirror image.

Outcome: the infinite-grid symbol is stable at the bad grids, so the
blow-ups are not an interior instability; they are a boundary mode at the end of the
interval facing the point asymmetry (mirroring the points moves it to the other end).

Run from the repo root:  python3 -m experiments.e10_symbol_stability
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_layer
from swimls_bvp.symbol import UnitSymbol, stability_margin

ROOT = Path(__file__).resolve().parents[1]
GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
POINTS = {"symmetric (1/3,2/3)": (1 / 3, 2 / 3), "Gauss": GAUSS, "asymmetric (0.15,0.55)": (0.15, 0.55)}
EPS = 1e-3
THETAS = np.linspace(1e-3, np.pi, 1500)


def main():
    rows = []
    print("(A) asymptotic stability margin M(lam -> 0), bump weight, c = supports.paper_c(mode, m)")
    for mode in ("hermite", "embedded"):
        for plabel, pts in POINTS.items():
            ms = []
            for m in range(3, 9):
                us = UnitSymbol(mode, m, pts)
                M, th = stability_margin(us, -1e-8, thetas=THETAS)
                E, O = us.patterns()
                ms.append(M)
                rows.append(dict(part="A", mode=mode, points=plabel, m=m, lam=0.0, margin=M,
                                 theta_min=th, detEO=E[0] * O[1] - E[1] * O[0]))
            print(f"  {mode:8s} {plabel:24s} m=3..8: " + " ".join(f"{v:7.3f}" for v in ms))

    print("(B) margin M(lam) on the boundary-layer problem; lam = -h^2/eps")
    lam_grid = -np.logspace(-2, np.log10(40), 60)
    marks = {n: -(1 / (n - 1)) ** 2 / EPS for n in (9, 17, 33, 65)}
    for mode, m in (("embedded", 4), ("embedded", 5), ("embedded", 6), ("hermite", 5)):
        us = UnitSymbol(mode, m, POINTS["asymmetric (0.15,0.55)"])
        Ms = [stability_margin(us, lam, thetas=THETAS)[0] for lam in lam_grid]
        at = {n: stability_margin(us, lam, thetas=THETAS)[0] for n, lam in marks.items()}
        for lam, M in zip(lam_grid, Ms):
            rows.append(dict(part="B", mode=mode, m=m, points="asymmetric (0.15,0.55)", lam=lam, margin=M))
        i = int(np.argmin(Ms))
        print(f"  {mode:8s} m={m}: min margin {Ms[i]:.3e} at lam = {lam_grid[i]:.2f};  at the grids: "
              + "  ".join(f"n={n} (lam={marks[n]:.2f}): {at[n]:.3e}" for n in marks), flush=True)

    print("(C) point-pair scan at n = 17 (lam = %.2f): margin vs error of the layer solve" % marks[17])
    P = problem_layer(EPS)
    x = np.linspace(0, 1, 17)
    for mode, m in (("embedded", 5), ("hermite", 5)):
        for s1 in (0.1, 0.15, 0.25):
            for s2 in np.round(np.arange(0.3, 0.96, 0.05), 2):
                us = UnitSymbol(mode, m, (s1, s2))
                M, _ = stability_margin(us, marks[17], thetas=THETAS)
                sol = solve_swimls(P, x, mode, m, 4 if mode == "embedded" else 2, None,
                                   per_interval=2, kind=(s1, s2))
                err = np.max(np.abs(sol.y - P.exact(x)[0]))
                rows.append(dict(part="C", mode=mode, m=m, s1=s1, s2=s2, lam=marks[17],
                                 margin=M, err_nodes=err, cond=sol.cond))
        sub = [r for r in rows if r["part"] == "C" and r["mode"] == mode]
        M_ = np.array([r["margin"] for r in sub])
        e_ = np.array([r["err_nodes"] for r in sub])
        rho = np.corrcoef(np.log(M_), np.log(e_))[0, 1]
        worst = sorted(sub, key=lambda r: -r["err_nodes"])[:4]
        print(f"  {mode} m={m}: corr(log margin, log error) = {rho:+.2f}; worst pairs: "
              + "; ".join(f"({r['s1']},{r['s2']}) err {r['err_nodes']:.1e} margin {r['margin']:.2e}"
                          for r in worst))
        best_margin = sorted(sub, key=lambda r: r["margin"])[:4]
        print("     smallest margins: " + "; ".join(
            f"({r['s1']},{r['s2']}) margin {r['margin']:.2e} err {r['err_nodes']:.1e}" for r in best_margin))

    print("(D) location of the blow-up: error peak and near-null vector, point pair vs mirror")
    for pts in ((0.15, 0.55), (0.45, 0.85)):
        for n in (9, 17, 33):
            x = np.linspace(0, 1, n)
            sol = solve_swimls(P, x, "embedded", 5, 4, None, per_interval=2, kind=pts)
            err = np.abs(sol.y - P.exact(x)[0])
            _, S, Vt = np.linalg.svd(sol.matrix)
            vy = np.abs(Vt[-1][0::2])
            rows.append(dict(part="D", mode="embedded", m=5, s1=pts[0], s2=pts[1], n=n,
                             err_nodes=err.max(), err_node=int(err.argmax()),
                             null_peak=int(vy.argmax()), sigma_ratio=S[-1] / S[0]))
            print(f"  points {pts}, n={n:3d}: max error {err.max():.1e} at node {err.argmax()}/{n - 1}, "
                  f"near-null vector peaks at node {vy.argmax()}, sigma_min/sigma_max {S[-1] / S[0]:.1e}")

    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "e10_symbol_stability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
