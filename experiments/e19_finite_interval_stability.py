"""E19 - stability on a finite interval: the factorization A = diag(I, B') D.

Unit grid 0..N, operator y'' (lam = 0) unless stated; swimls_bvp/finite.py.  The claims tested
(the paper, Section 5):

(A) symbol of B: b(theta) = S(theta) D(theta)^{-1} is smooth on the circle, det b(0) equals
    d0 = E(s1)O(s2) - E(s2)O(s1) of the parity theorem, and wind det b is the Fredholm index
    obstruction.  Table over variants, m = 3..8 and point sets; index map over point pairs.
(B) structure of B': exact factorization, independence of the boundary conditions, row decay,
    interior rows = Fourier coefficients of b.
(C) stability as N grows: |B'^{-1}|_inf and the entry pattern of Assumption 2 for A^{-1},
    with and without end closures; where the smallest singular vector of B' lives.
(D) lower-order term lam = -mu^2 / N^2 (fixed mu on the unit interval).

Run from the repo root:  python3 -m experiments.e19_finite_interval_stability
"""
import csv
from pathlib import Path

import numpy as np

from swimls_bvp.finite import (difference_matrix, factor, finite_matrix, symbol_B,
                               winding_det_B)
from swimls_bvp.symbol import UnitSymbol

ROOT = Path(__file__).resolve().parents[1]
GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
SYM = (1 / 3, 2 / 3)
POINTS = {"gauss": GAUSS, "(1/3,2/3)": SYM, "(0.15,0.55)": (0.15, 0.55), "(0.1,0.3)": (0.1, 0.3)}


def _w(w):
    return "n/a" if w is None else f"{w:+d}"


def closure(pts, k):
    """pts everywhere except symmetric points in the k intervals at each end."""
    if k == 0:
        return tuple(pts)
    return lambda i, N: SYM if (i < k or i >= N - 1 - k + 1) else tuple(pts)


def part_a(rows):
    print("(A) symbol b = S D^{-1}: det b(0) vs d0, min |det b|, winding number of det b")
    for mode in ("hermite", "embedded"):
        for name, pts in POINTS.items():
            out = []
            for m in range(3, 9):
                us = UnitSymbol(mode, m, pts, J=25)
                E, O = us.patterns()
                d0 = E[0] * O[1] - E[1] * O[0]
                db0 = np.linalg.det(symbol_B(us, 0.0)).real
                w, mn = winding_det_B(us, 1024)
                rows.append(dict(part="A", mode=mode, pts=name, m=m, d0=d0, detb0=db0,
                                 min_detb=mn, wind=w))
                out.append(f"m={m}: w={_w(w)} min={mn:.2g} rel={abs(db0 - d0) / abs(d0):.0e}")
            print(f"  {mode:8s} {name:12s} " + "  ".join(out), flush=True)
    print("  index map, wind det b over point pairs s1 < s2 (rows s1, columns s2; . = 0)")
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for mode, m in (("hermite", 5), ("hermite", 4), ("embedded", 4), ("embedded", 5)):
        print(f"  {mode} m={m}:   s2 = " + " ".join(f"{v:.2f}"[1:] for v in grid))
        for s1 in grid[:-1]:
            line = []
            for s2 in grid:
                if s2 <= s1:
                    line.append("   ")
                    continue
                w, mn = winding_det_B(UnitSymbol(mode, m, (s1, s2), J=25), 512)
                ch = "x" if w is None else ("." if w == 0 else f"{w:+d}"[0] + str(abs(w)))
                line.append(f"{ch:>3s}")
                rows.append(dict(part="A-map", mode=mode, m=m, s1=s1, s2=s2, wind=w, min_detb=mn))
            print(f"    s1={s1:.2f}        " + "".join(line), flush=True)


def part_b(rows):
    print("(B) structure of B' (N = 80)")
    N = 80
    for mode, m, name in (("embedded", 4, "gauss"), ("embedded", 5, "(0.15,0.55)"),
                          ("hermite", 5, "(0.1,0.3)")):
        pts = POINTS[name]
        A = finite_matrix(mode, m, pts, N)
        B, res = factor(A, N)
        A2 = finite_matrix(mode, m, pts, N, bc=("dirichlet", "neumann"))
        B2, _ = factor(A2, N, bc=("dirichlet", "neumann"))
        Bp = B[2:, 2:]
        off = max(np.max(np.abs(B[:2] - np.eye(2, B.shape[1]))), np.max(np.abs(B[2:, :2])))
        bcdiff = np.max(np.abs(B2[2:, 2:] - Bp))
        # decay: largest entry at interval distance d, over all rows
        cols = np.arange(2 * N) // 2
        dist = np.abs(cols[:, None] - cols[None, :])
        dec = [np.max(np.abs(Bp)[dist == d]) for d in (0, 2, 4, 8, 12)]
        # interior rows against the Fourier coefficients of b
        us = UnitSymbol(mode, m, pts, J=25)
        K = 128
        th = (np.arange(K) + 0.5) * 2 * np.pi / K
        bt = np.array([symbol_B(us, t) for t in th])
        i = N // 2
        err = 0.0
        for d in range(-6, 7):
            beta = np.mean(bt * np.exp(-1j * th * d)[:, None, None], axis=0).real
            blk = Bp[2 * i:2 * i + 2, 2 * (i + d):2 * (i + d) + 2]
            err = max(err, np.max(np.abs(beta - blk)))
        rows.append(dict(part="B", mode=mode, m=m, pts=name, factor_res=res, bc_independence=bcdiff,
                         block_offdiag=off, toeplitz_err=err, **{f"decay_d{d}": v for d, v in
                                                                 zip((0, 2, 4, 8, 12), dec)}))
        print(f"  {mode} m={m} {name}: |A - B D| = {res:.1e}, B = diag(I, B') up to {off:.1e}, "
              f"B'(DD) - B'(DN) = {bcdiff:.1e}, interior blocks vs Fourier coeff. of b: {err:.1e}")
        print(f"     largest |B'| entry at interval distance 0, 2, 4, 8, 12: "
              + ", ".join(f"{v:.1e}" for v in dec), flush=True)


def inf_norm_inv(M):
    return np.abs(np.linalg.inv(M)).sum(axis=1).max()


def where(v, N):
    """'left', 'right' or 'interior' for the bulk of |v| (v over intervals 0..N-1)."""
    w = np.abs(v[0::2]) + np.abs(v[1::2])
    c = np.sum(w * np.arange(N)) / np.sum(w) / N
    return "left" if c < 0.25 else "right" if c > 0.75 else "interior"


def part_c(rows):
    print("(C) stability as N grows: |B'^{-1}|_inf; Assumption 2 pattern of A^{-1} (scaled):")
    print("    Y = max |y-row, colloc. col| / N,  b = max |b-row, colloc. col|,  "
          "Yb = max |y-row, bc col|,  bb = N max |b-row, bc col|")
    cases = [("embedded", 4, "gauss", 0), ("embedded", 6, "gauss", 0),
             ("embedded", 5, "(0.15,0.55)", 0), ("hermite", 4, "(1/3,2/3)", 0),
             ("hermite", 5, "(0.15,0.55)", 0),
             ("hermite", 5, "(0.1,0.3)", 0), ("hermite", 5, "(0.1,0.3)", 2),
             ("embedded", 5, "(0.1,0.3)", 0), ("embedded", 5, "(0.1,0.3)", 2)]
    for mode, m, name, k in cases:
        w, _ = winding_det_B(UnitSymbol(mode, m, POINTS[name], J=25), 1024)
        print(f"  {mode} m={m} {name} closure={'sym x' + str(k) if k else 'none'} (wind {_w(w)}):")
        for N in (16, 32, 64, 128, 256, 512):
            A = finite_matrix(mode, m, closure(POINTS[name], k), N)
            B, _ = factor(A, N)
            Bp = B[2:, 2:]
            U, s, Vt = np.linalg.svd(Bp)
            if s[-1] < 1e-13 * s[0]:
                print(f"    N={N:4d}: sigma_min(B') = {s[-1]:.1e} (numerically singular)")
                rows.append(dict(part="C", mode=mode, m=m, pts=name, closure=k, N=N, wind=w,
                                 sigmin_Bp=s[-1]))
                break
            nb = inf_norm_inv(Bp)
            Ai = np.linalg.inv(A)
            Y = np.max(np.abs(Ai[0::2, 2:])) / N
            bb_ = np.max(np.abs(Ai[1::2, 2:]))
            Yb = np.max(np.abs(Ai[0::2, :2]))
            bbc = N * np.max(np.abs(Ai[1::2, :2]))
            loc = where(Vt[-1], N)
            rows.append(dict(part="C", mode=mode, m=m, pts=name, closure=k, N=N, wind=w,
                             sigmin_Bp=s[-1], normBpinv=nb, Y=Y, b=bb_, Yb=Yb, bb=bbc, where=loc))
            print(f"    N={N:4d}: |B'^-1| = {nb:9.3g}  sigma_min(B') = {s[-1]:.2e} ({loc:8s})  "
                  f"Y={Y:.3g} b={bb_:.3g} Yb={Yb:.3g} bb={bbc:.3g}", flush=True)


def part_d(rows):
    print("(D) lower-order term: lam = -mu^2/N^2, Gauss points; N^-2 |A^{-1}|_inf")
    for mode, m in (("embedded", 4), ("hermite", 5)):
        for mu in (1.0, 10.0, 30.0):
            vals = []
            for N in (16, 32, 64, 128, 256, 512):
                A = finite_matrix(mode, m, GAUSS, N, lam=-(mu / N) ** 2)
                v = inf_norm_inv(A) / N ** 2
                vals.append(v)
                rows.append(dict(part="D", mode=mode, m=m, mu=mu, N=N, scaled_norm=v))
            print(f"  {mode} m={m} mu={mu:4.0f}: " + "  ".join(f"{v:.3g}" for v in vals), flush=True)


def main():
    rows = []
    part_a(rows)
    part_b(rows)
    part_c(rows)
    part_d(rows)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "e19_finite_interval_stability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
