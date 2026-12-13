"""E13 - boundary modes as spurious symbol roots (normal-mode picture).

A Fourier mode with complex theta = theta_r + i kappa behaves like e^{i theta_r j} e^{-kappa j}:
kappa > 0 decays to the right (a mode living at the LEFT end), kappa < 0 decays to the
left (a mode living at the RIGHT end).  Roots of det S_lam(theta) other than the smooth
ones are spurious modes of the scheme; a boundary instability (GKS type) occurs when the
rows at an end admit such a mode.

(A) Roots of det S_lam near the real axis, at lam = 0 (h -> 0) and at the lam of the
    coarse-grid blow-ups, for the configurations of E10/E12 (verified by |det| ~ 0).
(B) Hermite m = 5, points (0.1, 0.3): predicted decay rate |kappa| of the right-end mode vs
    the rate at which sigma_min of the finite matrix collapses with n (Robin problem).
(C) Embedded m = 5, points (0.15, 0.55), boundary-layer problem at n = 17 (lam = -3.91):
    decay of the near-null vector away from the right end vs the right-end root.

Run from the repo root:  python3 -m experiments.e13_boundary_modes
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_layer, problem_robin
from swimls_bvp.symbol import UnitSymbol

ROOT = Path(__file__).resolve().parents[1]


def symbol_roots(us, lam, kappa_max=4.0):
    """Roots theta = theta_r + i kappa of det S_lam, theta_r in [0, pi], |kappa| <= kappa_max,
    excluding theta = 0 at lam = 0 (the smooth double root); each verified by |det|."""
    def f(v):
        d = np.linalg.det(us.matrix(v[0] + 1j * v[1], lam))
        return [d.real, d.imag]
    scale = max(abs(np.linalg.det(us.matrix(t, lam))) for t in np.linspace(0.3, np.pi, 7))
    out = []
    for r0 in np.linspace(0.1, np.pi, 10):
        for k0 in np.linspace(-kappa_max + 0.25, kappa_max - 0.25, 9):
            sol, _, ier, _ = fsolve(f, [r0, k0], full_output=True)
            if ier != 1 or abs(sol[1]) > kappa_max:
                continue
            res = abs(np.linalg.det(us.matrix(sol[0] + 1j * sol[1], lam)))
            if res > 1e-9 * scale:
                continue
            tr = abs(((sol[0] + np.pi) % (2 * np.pi)) - np.pi)
            if lam == 0.0 and tr < 1e-4 and abs(sol[1]) < 1e-4:
                continue
            key = (round(tr, 3), round(sol[1], 3))
            if key not in out:
                out.append(key)
    return sorted(out, key=lambda t: abs(t[1]))


def null_vector_decay(sol, end="right", skip=1, span=8):
    """Fit |v_j| ~ e^{-rate * dist} on the near-null vector, dist = distance from the end."""
    _, _, Vt = np.linalg.svd(sol.matrix)
    vy = np.abs(Vt[-1][0::2])
    if end == "right":
        vy = vy[::-1]
    d = np.arange(skip, skip + span)
    # sawtooth modes alternate in sign; use the envelope over pairs
    env = np.maximum(vy[d], vy[d + 1])
    return -np.polyfit(d, np.log(env), 1)[0]


def main():
    rows = []
    print("(A) spurious roots (|Re theta|, kappa); kappa < 0 lives at the right end")
    cases = [("hermite", 5, (0.1, 0.3), (0.0, -1.0)),
             ("hermite", 5, (0.15, 0.55), (0.0, -3.91)),
             ("embedded", 5, (0.15, 0.55), (0.0, -3.91)),
             ("embedded", 4, (0.15, 0.55), (0.0, -1.82)),
             ("hermite", 4, (1 / 3, 2 / 3), (0.0,)),
             ("embedded", 6, (1 / 3, 2 / 3), (0.0,))]
    for mode, m, s, lams in cases:
        us = UnitSymbol(mode, m, s)
        for lam in lams:
            r = symbol_roots(us, lam)
            rows.append(dict(part="A", mode=mode, m=m, s1=s[0], s2=s[1], lam=lam,
                             roots=";".join(f"{a}{b:+.3f}i" for a, b in r)))
            print(f"  {mode:8s} m={m} {str(tuple(round(v, 3) for v in s)):14s} lam={lam:6.2f}: "
                  + ", ".join(f"({a:.3f}, {b:+.3f})" for a, b in r[:6]), flush=True)

    print("(B) Hermite m=5, (0.1, 0.3): right-end mode, predicted vs measured decay rate")
    us = UnitSymbol("hermite", 5, (0.1, 0.3))
    # the weakest-damped right-end root (kappa < 0) governs the collapse
    pred = min(abs(b) for a, b in symbol_roots(us, 0.0) if b < 0)
    P = problem_robin()
    ns = np.arange(9, 42, 4)          # before sigma_min reaches round-off
    smin = []
    for n in ns:
        x = np.linspace(0, 1, n)
        sol = solve_swimls(P, x, "hermite", 5, 2, None, kind=(0.1, 0.3))
        sv = np.linalg.svd(sol.matrix, compute_uv=False)
        smin.append(sv[-1] / sv[0])
    rate_sigma = -np.polyfit(ns, np.log(smin), 1)[0]
    # (the near-null vector is not used here: with |kappa| ~ 0.12 the mode spans many nodes
    #  and is mixed with the smooth part, so a profile fit is not meaningful)
    print(f"  predicted |kappa| = {pred:.4f};  sigma_min/sigma_max decays at {rate_sigma:.4f} per node "
          f"(n = 9..41)")
    rows.append(dict(part="B", mode="hermite", m=5, s1=0.1, s2=0.3, lam=0.0, kappa_pred=pred,
                     rate_sigma=rate_sigma))

    print("(C) Embedded m=5, (0.15, 0.55), layer n = 17 (lam = -3.91): right-end mode")
    us = UnitSymbol("embedded", 5, (0.15, 0.55))
    r = symbol_roots(us, -3.91)
    right = [abs(b) for a, b in r if b < 0]
    x = np.linspace(0, 1, 17)
    sol = solve_swimls(problem_layer(1e-3), x, "embedded", 5, 4, None, kind=(0.15, 0.55))
    rate_vec = null_vector_decay(sol, "right", skip=1, span=5)
    print(f"  right-end roots |kappa| = {', '.join(f'{v:.3f}' for v in right[:3])};  "
          f"near-null vector decays at {rate_vec:.3f} per node from the right end")
    rows.append(dict(part="C", mode="embedded", m=5, s1=0.15, s2=0.55, lam=-3.91,
                     kappa_pred=right[0] if right else np.nan, rate_vector=rate_vec))

    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "e13_boundary_modes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
