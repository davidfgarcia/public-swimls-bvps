"""E32 - winding number of det b over point pairs, certified by constant-term dominance.

E19's index map samples det b(theta) on the circle and leaves a pair unclassified when
min |det b| < 1e-3 (the sampled angle is not reliable there).  For the bump weight b is a
trigonometric polynomial, so det b(theta) = sum_{|k| <= K} c_k e^{i k theta} is one too.  If
|c_0| > sum_{k != 0} |c_k|, then det b never vanishes on the circle and has winding number 0
(Rouche, comparing with the constant c_0).  The margin |c_0| - sum_{k != 0} |c_k| is printed.
This script is a floating-point estimate: the coefficients come from an FFT of double-precision
samples of det b at 4K points, with theta = 0 replaced by the average at +-0.001 (symbol_B), so the
coefficients carry that approximation (the discarded FFT tail reaches 7.8e-7 at m = 5, (0.45, 0.55))
and the tail does not bound the error of the retained coefficients.  The rigorous version is
e32_interval_certificate.py (exact points i/20, interval arithmetic, exact division by (w - 1)^2);
the paper quotes its bounds.  Over the 342 pairs the margins of the two differ by at most 2.3e-5
(the error of this FFT estimate), well below the smallest margin 8.0e-4; both certify every pair.

Pairs: s1 < s2 on the 0.05 grid in (0, 1) (171 pairs), embedded variant, m = 4, 5, the default
supports, as in E19's index map.  The three pairs that E19 leaves unclassified (embedded m = 4)
are listed separately.  Run from the repo root:  python3 -m experiments.e32_winding_by_dominance
"""
import csv
import sys
from pathlib import Path

import numpy as np

from swimls_bvp.finite import symbol_B
from swimls_bvp.symbol import UnitSymbol

ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)
FLAGGED = [(0.05, 0.10), (0.05, 0.95), (0.90, 0.95)]


def det_coefficients(us, K=16):
    th = 2 * np.pi * np.arange(4 * K) / (4 * K)
    d = np.array([np.linalg.det(symbol_B(us, t)) for t in th])
    c = np.fft.fft(d) / len(th)                       # c[k] for k = 0..4K-1 (negative k wrapped)
    k = np.fft.fftfreq(len(th), 1.0 / len(th)).astype(int)
    keep = np.abs(k) <= K
    return {int(kk): complex(cc) for kk, cc in zip(k[keep], c[keep])}, float(np.abs(c[~keep]).max())


def main():
    rows = []
    print("embedded variant, constant-term dominance of det b (margin = |c_0| - sum_{k!=0} |c_k|)")
    for m in (4, 5):
        margins = []
        for i, s1 in enumerate(GRID):
            for s2 in GRID[i + 1:]:
                us = UnitSymbol("embedded", m, (float(s1), float(s2)), J=25)
                c, resid = det_coefficients(us)
                rest = sum(abs(v) for k, v in c.items() if k != 0)
                margin = abs(c[0]) - rest
                deg = max((k for k, v in c.items() if abs(v) > 1e-14 * abs(c[0])), default=0)
                margins.append((margin, s1, s2))
                rows.append(dict(m=m, s1=s1, s2=s2, c0=c[0].real, c0_imag=c[0].imag, rest=rest, margin=margin,
                                 fft_residual=resid, degree=deg, wind0_certified=margin > 0))
                if m == 4 and (float(s1), float(s2)) in FLAGGED:
                    terms = " + ".join(f"({v.real:.6e})w^{k}" for k, v in sorted(c.items()) if abs(v) > 1e-14)
                    print(f"  m=4 flagged pair ({s1:.2f}, {s2:.2f}): det b = {terms}")
                    print(f"      margin {margin:.6e}, FFT residual {resid:.1e}")
        mn = min(margins)
        n_ok = sum(1 for x in margins if x[0] > 0)
        print(f"  m={m}: {n_ok} of {len(margins)} pairs certified (winding 0); smallest margin "
              f"{mn[0]:.6e} at ({mn[1]:.2f}, {mn[2]:.2f})")
    with open(ROOT / "results" / "e32_winding_by_dominance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
