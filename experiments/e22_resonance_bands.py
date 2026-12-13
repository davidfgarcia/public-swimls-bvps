"""E22 - real-axis resonance bands for the paper's supports (bump weight).

With the Gaussian weight (c = 2) the embedded variant had the sign structure found earlier (single
zeros s_psi < s_E) and the sharp criterion s1 < s_psi. With the bump weight at the small
supports of supports.PAPER_C that structure changes (E18 rerun), so this experiment computes the
unsafe sets directly.

For a symmetric pair (s, 1 - s), the parities give det S(0) = -2 R_a(s) R_b(s) and
det S(pi) = 2 tR_a(s) tR_b(s), so the pair resonates at some kappa = eps/h^2 > 0 iff one of the
four single-point residuals vanishes for some kappa:
  theta = 0 : R_a = E + psi_2/kappa  (embedded; R_a = 1 for Hermite),  R_b = psi_1 - kappa O
  theta = pi: tR_a, tR_b (sawtooth data; formulas as in E18 part B, Hermite without the
              psi_2 slot)
R_a vanishes iff E psi_2 < 0, R_b iff psi_1 O > 0; kappa tR_a (a quadratic, embedded) and tR_b are\ntested for positive real roots exactly (the earlier scan over kappa is kept for comparison).
(A) bands of unsafe s in (0, 1/2) for every (variant, m) of the table, and whether Gauss
    points (0.211) and (1/3, 2/3) are safe; (B) a check of the bands with real_axis_crossings
    for symmetric pairs; (C) a pair map for asymmetric pairs (embedded m = 4, 6; 0.025 grid).

Writes results/e22_resonance_bands.{csv,log}.  Run:  python3 -m experiments.e22_resonance_bands
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import solve_swimls
from swimls_bvp.problems import problem_layer
from swimls_bvp.supports import DEFAULT_WEIGHT, PAPER_C, paper_c
from swimls_bvp.swimls1d import SWIMLS1D
from swimls_bvp.symbol import UnitSymbol, real_axis_crossings

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
NODES = np.arange(-30, 31, dtype=float)
GAUSS_S = 0.5 - 0.5 / np.sqrt(3)
KAP = np.logspace(-5, 5, 401)


class Sums:
    """Unit-grid sums psi_r = sum_j Phi_r(s - j) and the alternating sums tpsi_r."""

    def __init__(self, mode, m, c):
        self.orders = (0, 1, 2) if mode == "embedded" else (0, 1)
        K = len(self.orders)
        self.op = SWIMLS1D(NODES, self.orders, m, 4 if mode == "embedded" else 2, c,
                           cutoff=0.0, weight=DEFAULT_WEIGHT)
        alt = np.repeat((-1.0) ** NODES, K)
        self.unit = [np.array([1.0 if q == r else 0.0 for _ in NODES for q in self.orders])
                     for r in range(K)]
        self.alt = [u * alt for u in self.unit]

    def at(self, s):
        out = {}
        for r in range(len(self.orders)):
            u0, _, u2 = self.op.evaluate([s], self.unit[r])
            v0, _, v2 = self.op.evaluate([s], self.alt[r])
            out[f"psi{r}"], out[f"psi{r}pp"] = u0[0], u2[0]
            out[f"tpsi{r}"], out[f"tpsi{r}pp"] = v0[0], v2[0]
        return out


def has_positive_root(coeffs, tol=1e-14):
    """Exact test: does the polynomial sum_k coeffs[k] kappa^k (coeffs low to high) vanish for some
    kappa > 0?  Vanishing leading coefficients are dropped; an identically zero polynomial
    counts as vanishing (every kappa resonates)."""
    c = np.array(coeffs, dtype=float)
    scale = max(np.abs(c).max(), 1.0)
    c[np.abs(c) < tol * scale] = 0.0
    while len(c) and c[-1] == 0.0:
        c = c[:-1]
    if len(c) == 0:
        return True
    if len(c) == 1:
        return False
    if len(c) == 2:                                   # c0 + c1 kappa
        return -c[0] / c[1] > 0
    a0, a1, a2 = c[0], c[1], c[2]                     # a0 + a1 kappa + a2 kappa^2
    disc = a1 * a1 - 4 * a2 * a0
    if disc < 0:
        return False
    r = np.sqrt(disc)
    return any(x > 0 for x in ((-a1 + r) / (2 * a2), (-a1 - r) / (2 * a2)))


def unsafe(mode, v, scan=False):
    """Which single-point residuals vanish for some kappa > 0.  theta = 0: sign tests (R_a, R_b
    are linear in 1/kappa resp. kappa).  theta = pi: exact positive roots of the polynomials
    kappa * tR_a (quadratic, embedded) or tR_a (linear, Hermite) and tR_b (linear); with
    scan=True the earlier sign-change scan over KAP (401 values in [1e-5, 1e5]) instead."""
    emb = mode == "embedded"
    E = 1 - v["psi2pp"] if emb else 1.0
    p2 = v["psi2"] if emb else 0.0
    Ra = emb and E * p2 < 0
    Rb = v["psi1"] * v["psi1pp"] > 0
    A, B = (v["tpsi0"] - v["tpsi2pp"]) if emb else v["tpsi0"], v["tpsi0pp"]
    Cq = v["tpsi2"] if emb else 0.0
    if scan:
        ta = A - KAP * B + (Cq / KAP if emb else 0.0)
        tb = v["tpsi1"] - KAP * v["tpsi1pp"]
        tRa, tRb = bool(np.any(ta[:-1] * ta[1:] <= 0)), bool(np.any(tb[:-1] * tb[1:] <= 0))
    else:
        tRa = has_positive_root([Cq, A, -B]) if emb else has_positive_root([A, -B])
        tRb = has_positive_root([v["tpsi1"], -v["tpsi1pp"]])
    return dict(Ra=bool(Ra), Rb=bool(Rb), tRa=tRa, tRb=tRb)


def d0_symmetric(mode, v):
    """d0 = E(s1) O(s2) - E(s2) O(s1) = -2 E(s) O(s) for the pair (s, 1 - s); O = psi_1''."""
    E = 1 - v["psi2pp"] if mode == "embedded" else 1.0
    return -2.0 * E * v["psi1pp"]


def bands(xs, flags, step):
    pts = xs[np.array(flags, dtype=bool)]
    if len(pts) == 0:
        return []
    br = np.where(np.diff(pts) > 1.5 * step)[0]
    return list(zip(np.r_[pts[0], pts[br + 1]], np.r_[pts[br], pts[-1]]))


def fmt(bs):
    return " u ".join(f"[{a:.3f}, {b:.3f}]" for a, b in bs) or "none"


def part_d():
    """(D) layer solves at the predicted resonance, symmetric pairs inside a band, n = 65."""
    print("(D) layer solves, n = 65, symmetric pairs inside a band; eps = kappa h^2 swept over "
          "0.5..1.5 kappa*; error relative to Gauss points at the same kappa")
    rows = []
    n = 65
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    lams = -1.0 / np.logspace(-4, 4, 321)
    G = (GAUSS_S, 1 - GAUSS_S)
    for mode, m, s in (("embedded", 4, 0.177), ("hermite", 4, 0.119), ("embedded", 5, 0.449),
                       ("hermite", 6, 0.134), ("embedded", 6, 0.300)):
        pts = (s, 1 - s)
        cr = real_axis_crossings(UnitSymbol(mode, m, pts, J=25), lams)
        ks = sorted(-1 / l for _, l in cr)
        kc = min(ks, key=lambda k: abs(np.log(k))) if ks else 1.0
        a = 4 if mode == "embedded" else 2
        ratios = []
        for k in kc * np.linspace(0.5, 1.5, 41):
            P = problem_layer(float(k * h * h))
            e = np.max(np.abs(solve_swimls(P, x, mode, m, a, kind=pts).y - P.exact(x)[0]))
            g = np.max(np.abs(solve_swimls(P, x, mode, m, a, kind=G).y - P.exact(x)[0]))
            ratios.append(e / g)
        pred = f"kappa* = {kc:.4g}" if ks else "no crossing"
        rows.append(dict(part="D", mode=mode, m=m, s1=s, kappa_pred=kc if ks else np.nan,
                         ratio_peak=max(ratios), ratio_median=float(np.median(ratios))))
        print(f"  {mode:8s} m={m} ({s}, {1 - s:.3f}) {pred:18s}: max error / Gauss = "
              f"{max(ratios):.1e}, median {np.median(ratios):.1f}", flush=True)
    return rows


def main():
    if "--part-d" in sys.argv:
        rows = part_d()
        with open(ROOT / "results" / "e22d_layer_solves.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return
    rows = []
    step = 0.0025
    xs = np.arange(0.005, 0.4951, step)
    lams = -1.0 / np.logspace(-4, 4, 321)
    print("(A) unsafe s in (0, 1/2) for symmetric pairs (s, 1-s), paper supports, bump weight")
    allbands = {}
    for (mode, m), c in PAPER_C.items():
        S = Sums(mode, m, c)
        V = [S.at(x) for x in xs]
        U = [unsafe(mode, v) for v in V]
        Uscan = [unsafe(mode, v, scan=True) for v in V]
        agree = sum(1 for u, w in zip(U, Uscan) if any(u.values()) == any(w.values()))
        d0min = min(abs(d0_symmetric(mode, v)) for v in V)
        b = {k: bands(xs, [u[k] for u in U], step) for k in ("Ra", "Rb", "tRa", "tRb")}
        union = bands(xs, [any(u.values()) for u in U], step)
        allbands[(mode, m)] = union
        g = any(unsafe(mode, S.at(GAUSS_S)).values())
        t = any(unsafe(mode, S.at(1 / 3)).values())
        rows.append(dict(part="A", mode=mode, m=m, c=c, **{k: fmt(v) for k, v in b.items()},
                         unsafe=fmt(union), gauss_unsafe=g, third_unsafe=t))
        print(f"  {mode:8s} m={m} c={c:4.2f}: theta=0 R_a {fmt(b['Ra'])}; R_b {fmt(b['Rb'])}; "
              f"theta=pi tR_a {fmt(b['tRa'])}; tR_b {fmt(b['tRb'])}", flush=True)
        print(f"      unsafe s: {fmt(union)};  Gauss unsafe: {g};  (1/3, 2/3) unsafe: {t}",
              flush=True)
        print(f"      exact test vs the old 401-value scan: same verdict at {agree} of {len(xs)} "
              f"sampled s;  min |d0| over the sampled s: {d0min:.3g}", flush=True)
        rows[-1].update(scan_agree=agree, n_s=len(xs), d0_min=d0min)
    print("(B) check with real_axis_crossings on symmetric pairs (kappa in [1e-4, 1e4])")
    for (mode, m), union in allbands.items():
        checks = []
        for a, bnd in union[:3]:
            s = 0.5 * (a + bnd)
            cr = real_axis_crossings(UnitSymbol(mode, m, (s, 1 - s), J=25), lams)
            checks.append(f"s={s:.3f}: {'resonates' if cr else 'NO crossing'}")
        for s in (GAUSS_S, 1 / 3, 0.3):
            cr = real_axis_crossings(UnitSymbol(mode, m, (s, 1 - s), J=25), lams)
            checks.append(f"s={s:.3f}: {'resonates' if cr else 'safe'}")
        rows.append(dict(part="B", mode=mode, m=m, checks="; ".join(checks)))
        print(f"  {mode:8s} m={m}: " + "; ".join(checks), flush=True)
    print("(C) asymmetric pairs, embedded: real-axis crossings (. safe, 0 constant, p sawtooth, B both)")
    s1s = np.round(np.arange(0.025, 0.476, 0.025), 3)
    s2s = np.round(1 - s1s[::-1], 3)
    for m in (4, 6):
        print(f"  m={m}, c={paper_c('embedded', m)}")
        print("   s1\\s2 " + " ".join(f"{v:5.3f}" for v in s2s))
        for s1 in s1s:
            line = []
            for s2 in s2s:
                cr = real_axis_crossings(UnitSymbol("embedded", m, (s1, s2), J=25), lams)
                t0 = any(t == 0.0 for t, _ in cr)
                tp = any(t > 0 for t, _ in cr)
                ch = "B" if (t0 and tp) else "0" if t0 else "p" if tp else "."
                line.append(f"    {ch}")
                rows.append(dict(part="C", mode="embedded", m=m, s1=s1, s2=s2, theta0=t0,
                                 thetapi=tp))
            print(f"   {s1:5.3f} " + " ".join(line), flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(ROOT / "results" / "e22_resonance_bands.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
