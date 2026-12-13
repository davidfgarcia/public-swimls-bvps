"""E18 - the constant-mode criterion: reduction to sign facts, the theta = pi analogue, safe pairs.

Model -kappa y'' + y = 0 in grid units (kappa = eps / h^2 = -1/lam); embedded variant,
second-derivative slot y_i / kappa.  Unit-grid sums
    psi_r(s) = sum_j Phi_r(s - j)            (periodic;  psi_0 = 1)
    tpsi_r(s) = sum_j (-1)^j Phi_r(s - j)   (antiperiodic)
give the residuals of the two real-axis Bloch modes (the paper, Section 5):

  theta = 0:  R_a = E + psi_2 / kappa,  E = 1 - psi_2'';     R_b = psi_1 - kappa O,  O = psi_1''
  theta = pi: tR_a = (tpsi_0 - tpsi_2'') - kappa tpsi_0'' + tpsi_2 / kappa;  tR_b = tpsi_1 - kappa tpsi_1''
and det S(theta) = R_a(s1) R_b(s2) - R_a(s2) R_b(s1) (same with tildes).

(A) theta = 0 sign structure on (0, 1/2), m = 3..8, c = 1.5, 2, 3: psi_1 > 0, O < 0, and
    the single zeros s_psi of psi_2 and s_E of E.  Unsafe band for one point: (s_psi, s_E)
    (and its mirror), where R_a vanishes at kappa = -psi_2 / E.
(A') the same sign facts for the Hermite variant, where R_a = 1.
(B) theta = pi: the set of s in (0, 1/2) where tR_a or tR_b vanishes for some kappa > 0
    (the unsafe set for symmetric pairs), m = 3..8, c = supports.paper_c (bump).
(C) pair map, m = 4 and 6, c = supports.paper_c: for s1 in (0, 1/2), s2 in (1/2, 1), real-axis crossings of
    det S_lam(0) and det S_lam(pi) over kappa in [1e-4, 1e4]; classify safe / theta = 0 /
    theta = pi, compare with the predicted bands.
(D) confirming solves of the layer problem: predicted resonances and predicted safe pairs.

Run from the repo root:  python3 -m experiments.e18_constant_mode_criterion
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from swimls_bvp.supports import DEFAULT_WEIGHT, paper_c, RESULTS_SUFFIX
from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import manufactured, _x
from swimls_bvp.swimls1d import SWIMLS1D
from swimls_bvp.symbol import UnitSymbol, real_axis_crossings
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
NODES = np.arange(-30, 31, dtype=float)
GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
C_STEPS = (0.0, 0.5, 1.0)     # c = paper_c(mode, m) + step (bump weight)


class Sums:
    """psi_r, tpsi_r and their second derivatives on the unit grid (embedded variant)."""

    def __init__(self, m, c=None):
        c = paper_c("embedded", m) if c is None else c
        self.op = SWIMLS1D(NODES, (0, 1, 2), m, 4, c, cutoff=0.0, weight=DEFAULT_WEIGHT)
        alt = np.repeat((-1.0) ** NODES, 3)
        self.unit = [np.array([1.0 if q == r else 0.0 for _ in NODES for q in (0, 1, 2)])
                     for r in range(3)]
        self.alt = [u * alt for u in self.unit]

    def at(self, s):
        out = {}
        for r in range(3):
            u0, _, u2 = self.op.evaluate([s], self.unit[r])
            v0, _, v2 = self.op.evaluate([s], self.alt[r])
            out[f"psi{r}"], out[f"psi{r}pp"] = u0[0], u2[0]
            out[f"tpsi{r}"], out[f"tpsi{r}pp"] = v0[0], v2[0]
        return out


def zeros(f, grid):
    v = np.array([f(x) for x in grid])
    return [brentq(f, grid[i], grid[i + 1]) for i in range(len(grid) - 1) if v[i] * v[i + 1] < 0]


def part_a(rows):
    print("(A) theta = 0 on (0, 1/2): psi_1 > 0, O < 0; zeros s_psi of psi_2 and s_E of E")
    grid = np.linspace(0.005, 0.495, 99)
    for dc in C_STEPS:
        for m in range(3, 9):
            c = paper_c("embedded", m) + dc
            S = Sums(m, c)
            vals = [S.at(x) for x in grid]
            p1 = all(v["psi1"] > 0 for v in vals)
            on = all(v["psi1pp"] < 0 for v in vals)
            zp = zeros(lambda x: S.at(x)["psi2"], grid)
            ze = zeros(lambda x: 1 - S.at(x)["psi2pp"], grid)
            sign_ok = (len(zp) == 1 and len(ze) == 1 and zp[0] < ze[0]
                       and vals[0]["psi2"] > 0 and 1 - vals[0]["psi2pp"] > 0)
            rows.append(dict(part="A", m=m, c=c, psi1_pos=p1, O_neg=on,
                             s_psi=zp[0] if zp else np.nan, s_E=ze[0] if ze else np.nan,
                             structure_ok=sign_ok))
            print(f"  c={c} m={m}: psi_1>0 {p1}, O<0 {on}, s_psi = {', '.join(f'{z:.4f}' for z in zp)}, "
                  f"s_E = {', '.join(f'{z:.4f}' for z in ze)}, single zeros with s_psi < s_E: {sign_ok}",
                  flush=True)


def part_a_hermite(rows):
    print("(A') Hermite variant (no second-derivative slot): R_a = 1, so det S(0) = R_b(s2) - R_b(s1);")
    print("     psi_1 > 0 and O < 0 on (0, 1/2) make it negative for every pair s1 < 1/2 < s2")
    grid = np.linspace(0.005, 0.495, 99)
    for dc in C_STEPS:
        res = []
        for m in range(3, 9):
            c = paper_c("hermite", m) + dc
            op = SWIMLS1D(NODES, (0, 1), m, 2, c, cutoff=0.0, weight=DEFAULT_WEIGHT)
            d1 = np.array([1.0 if q == 1 else 0.0 for _ in NODES for q in (0, 1)])
            u0, _, u2 = op.evaluate(grid, d1)
            ok = bool(np.all(u0 > 0) and np.all(u2 < 0))
            res.append(f"m={m}: {ok}")
            rows.append(dict(part="A'", m=m, c=c, hermite_signs_ok=ok))
        print(f"  c = paper_c + {dc}: " + "  ".join(res), flush=True)


def part_b(rows):
    print("(B) theta = pi: s in (0, 1/2) where tR_a or tR_b vanishes for some kappa > 0")
    grid = np.linspace(0.005, 0.495, 197)
    kap = np.logspace(-4, 4, 161)
    for m in range(3, 9):
        S = Sums(m)
        bad_a, bad_b = [], []
        for x in grid:
            v = S.at(x)
            ra = (v["tpsi0"] - v["tpsi2pp"]) - kap * v["tpsi0pp"] + v["tpsi2"] / kap
            rb = v["tpsi1"] - kap * v["tpsi1pp"]
            if np.any(ra[:-1] * ra[1:] < 0):
                bad_a.append(x)
            if np.any(rb[:-1] * rb[1:] < 0):
                bad_b.append(x)

        def intervals(pts):
            if not pts:
                return "none"
            pts = np.array(pts)
            breaks = np.where(np.diff(pts) > 0.004)[0]
            starts = np.r_[pts[0], pts[breaks + 1]]
            ends = np.r_[pts[breaks], pts[-1]]
            return " u ".join(f"[{a:.3f}, {b:.3f}]" for a, b in zip(starts, ends))
        print(f"  m={m}: tR_a can vanish for s in {intervals(bad_a)};  tR_b can vanish for s in "
              f"{intervals(bad_b)}", flush=True)
        rows.append(dict(part="B", m=m, tRa_band=intervals(bad_a), tRb_band=intervals(bad_b)))


def part_c(rows):
    print("(C) pair map: real-axis crossings over kappa in [1e-4, 1e4] (rows s1, columns s2)")
    lams = -1.0 / np.logspace(-4, 4, 321)
    s1s = np.round(np.arange(0.05, 0.50, 0.05), 3)
    s2s = np.round(np.arange(0.55, 0.96, 0.05), 3)
    for m in (4, 6):
        print(f"  m={m}:  . safe   0 constant mode   p sawtooth   B both")
        print("   s1\\s2 " + " ".join(f"{v:4.2f}" for v in s2s))
        for s1 in s1s:
            line = []
            for s2 in s2s:
                cr = real_axis_crossings(UnitSymbol("embedded", m, (s1, s2), J=25), lams)
                t0 = any(t == 0.0 for t, _ in cr)
                tp = any(t > 0 for t, _ in cr)
                ch = "B" if (t0 and tp) else "0" if t0 else "p" if tp else "."
                line.append(f"   {ch}")
                rows.append(dict(part="C", m=m, s1=s1, s2=s2, theta0=t0, thetapi=tp,
                                 kappas=";".join(f"{t:.3f}:{-1 / l:.4g}" for t, l in cr)))
            print(f"   {s1:4.2f}  " + " ".join(line))


def layer(eps):
    e = sp.Rational(float(eps))
    s = sp.sqrt(e)
    y = (sp.exp(-_x / s) + sp.exp(-(1 - _x) / s)) / (1 + sp.exp(-1 / s)) + sp.cos(sp.pi * _x)
    return manufactured(y, -e, sp.Integer(0), sp.Integer(1), 0.0, 1.0)


def part_d(rows):
    print("(D) layer solves, n = 65, eps = kappa h^2 swept over 0.5..1.5 kappa*; error relative to")
    print("    Gauss points at the same kappa (Gauss: no real-axis crossing at any kappa)")
    n = 65
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    lams = -1.0 / np.logspace(-4, 4, 321)
    cases = [(4, (0.45, 0.55), "pi"), (4, (0.15, 0.55), "pi"), (4, (0.15, 0.55), "0"),
             (6, (0.15, 0.55), "0"), (4, (0.4, 0.6), "0"), (4, (0.3, 0.7), None)]
    for m, pts, want in cases:
        cr = real_axis_crossings(UnitSymbol("embedded", m, pts, J=25), lams)
        sel = sorted((-1 / l) for t, l in cr if (want == "pi" and t > 0) or (want == "0" and t == 0))
        # the crossing closest to kappa ~ 1 (the resolved range; smaller kappa means a layer
        # far below the grid scale)
        kc = min(sel, key=lambda k: abs(np.log(k))) if sel else 0.5
        ks = kc * np.linspace(0.5, 1.5, 41)
        ratios, errs = [], []
        for k in ks:
            P = layer(k * h * h)
            e = np.max(np.abs(solve_swimls(P, x, "embedded", m, 4, None, kind=pts).y - P.exact(x)[0]))
            g = np.max(np.abs(solve_swimls(P, x, "embedded", m, 4, None, kind=GAUSS).y - P.exact(x)[0]))
            errs.append(e)
            ratios.append(e / g)
        i = int(np.argmax(ratios))
        label = f"{pts} theta={want}" if want else f"{pts} no crossing"
        rows.append(dict(part="D", m=m, s1=pts[0], s2=pts[1], mode=want or "none",
                         kappa_pred=kc if sel else np.nan, kappa_peak=ks[i],
                         ratio_peak=ratios[i], ratio_median=float(np.median(ratios))))
        pred = f"kappa* = {kc:.4g}" if sel else "none"
        print(f"  m={m} {label:24s} {pred:18s}: max error / Gauss = {ratios[i]:.1e} at "
              f"{ks[i] / kc:.2f} kappa*, median ratio {np.median(ratios):.1f}", flush=True)


def main():
    rows = []
    part_a(rows)
    part_a_hermite(rows)
    part_b(rows)
    part_c(rows)
    part_d(rows)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / f"e18_constant_mode_criterion{RESULTS_SUFFIX}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
