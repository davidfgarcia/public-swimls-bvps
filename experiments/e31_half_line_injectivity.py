"""E31 - injectivity of the half-line operator W_+ = T(b) + K on interval differences (z, g),
with no boundary row: a direct numerical form of the criterion of Theorem 5.2(c).

Theorem 5.2(c): with wind det b = 0, W_+ is invertible iff it is injective on l^2(N; C^2), where
W_+ acts on the Hermite differences z_i = y_{i+1} - y_i - (b_i + b_{i+1})/2, g_i = b_{i+1} - b_i
(b = h y') of the intervals i = 0, 1, 2, ... of a left half-line, through the collocation rows
of those intervals (principal part, lam = 0; for the embedded variant the slot of the
homogeneous equation is 0).  No boundary row enters: the boundary conditions only act on the
two affine coordinates (y_0, b_0), which the collocation rows annihilate (Lemma 5.1).

Test.  A kernel element x = (x_j)_{j >= 0}, x_j in C^2, satisfies the interior recurrence
sum_d beta_d x_{k+d} = 0 for every row block k >= k0 (rows beyond the end effects are exactly
Toeplitz for the bump weight).  So on j >= P (P > k0 + W) it is a combination of the decaying
solutions x_j = w^(j-P) v, P(w) v = 0, 0 < |w| < 1, of the matrix polynomial
P(w) = sum_d beta_d w^(d+W), and its first P blocks are free (this "finite prefix" also holds any
finite-support part, e.g. a vector in the null space of an extreme block beta_{+-W}).  The
candidate space C = span{prefix unit vectors, decaying tails} has dimension 2P + d; the rows of
W_+ for the blocks k < P + W act on it (the later rows vanish on C by construction).  W_+ is
injective iff this matrix has full column rank.  The columns are orthonormalized in the l^2 norm
of the half-line sequence before the singular values are taken, so the smallest one is a
quantitative margin (not tied to the arbitrary scaling of the modes).

Configurations: Gauss points, the supports of Table 2 (paper_c), bump weight.
Run from the repo root:  python3 -m experiments.e31_half_line_injectivity   (seconds)
"""
import sys

import numpy as np
from scipy.linalg import eig

from swimls_bvp.boundary import VARIANTS
from swimls_bvp.bvp import collocation_points
from swimls_bvp.supports import DEFAULT_WEIGHT, paper_c
from swimls_bvp.swimls1d import SWIMLS1D

GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
CONFIGS = [("embedded", 6), ("embedded", 4), ("hermite", 4), ("hermite", 6)]


def zg_rows(mode, m, c, M=80):
    """Collocation rows of the intervals 0..M-1 of the left half-line (nodes 0..M), written on
    (y_0, b_0, z_0, g_0, ..., z_{M-1}, g_{M-1}).  Returns the rows on (z, g) and the largest
    entry of the two affine columns (which must vanish)."""
    orders, alpha = VARIANTS[mode]
    nodes = np.arange(M + 1, dtype=float)
    op = SWIMLS1D(nodes, orders, m, alpha, c, weight=DEFAULT_WEIGHT)
    n = M + 1
    T = np.zeros((op.R, 2 * n))                      # nodal (y_i, b_i) -> SWIMLS data (slot 0)
    for i in range(n):
        T[op.index(i, 0), 2 * i] = 1.0
        T[op.index(i, 1), 2 * i + 1] = 1.0
    xs = collocation_points(nodes, kind=GAUSS)
    R = np.array([op.phi(x)[2] @ T for x in xs])      # second derivative rows, unit grid
    # D: nodal -> (y0, b0, z_0, g_0, ...);  R_zg = R D^{-1}
    D = np.zeros((2 * n, 2 * n))
    D[0, 0] = D[1, 1] = 1.0
    for i in range(M):
        D[2 + 2 * i, 2 * (i + 1)] += 1.0
        D[2 + 2 * i, 2 * i] -= 1.0
        D[2 + 2 * i, 2 * i + 1] -= 0.5
        D[2 + 2 * i, 2 * (i + 1) + 1] -= 0.5
        D[3 + 2 * i, 2 * (i + 1) + 1] += 1.0
        D[3 + 2 * i, 2 * i + 1] -= 1.0
    Rzg = R @ np.linalg.inv(D)
    return Rzg[:, 2:], np.abs(Rzg[:, :2]).max()


def blocks(W_rows, M, c):
    """Toeplitz blocks beta_d, |d| <= ceil(c) + 1 (Lemma 5.1: B' is banded), from an interior row
    block; the largest entry outside the band (rounding only); and the end range k0 (first row
    block from which all rows are exactly Toeplitz)."""
    k = M // 2
    Bk = W_rows[2 * k: 2 * k + 2]
    band = int(np.ceil(c)) + 1
    beta, outside = {}, 0.0
    for j in range(M):
        blk = Bk[:, 2 * j: 2 * j + 2]
        if abs(j - k) <= band:
            if np.abs(blk).max() > 1e-12 * np.abs(Bk).max():
                beta[j - k] = blk
        else:
            outside = max(outside, np.abs(blk).max())
    blocks.outside = outside
    Wd = max(abs(d) for d in beta)
    k0 = 0
    for kk in range(M // 2):
        row = np.zeros((2, 2 * M))
        for d, b in beta.items():
            if 0 <= kk + d < M:
                row[:, 2 * (kk + d): 2 * (kk + d) + 2] = b
        if np.abs(W_rows[2 * kk: 2 * kk + 2] - row).max() > 1e-11 * np.abs(Bk).max():
            k0 = kk + 1
    return beta, Wd, k0


def decaying_modes(beta, Wd):
    """(w, v) with P(w) v = 0, 0 < |w| < 1, P(w) = sum_d beta_d w^(d+Wd) (degree 2 Wd)."""
    deg = 2 * Wd
    A = [beta.get(l - Wd, np.zeros((2, 2))) for l in range(deg + 1)]
    n = 2
    L = np.zeros((n * deg, n * deg), dtype=complex)
    Mm = np.eye(n * deg, dtype=complex)
    L[: n * (deg - 1), n:] = np.eye(n * (deg - 1))
    for l in range(deg):
        L[n * (deg - 1):, n * l: n * (l + 1)] = -A[l]
    Mm[n * (deg - 1):, n * (deg - 1):] = A[deg]
    w, V = eig(L, Mm)
    out = [(z, vec[:n] / np.linalg.norm(vec[:n])) for z, vec in zip(w, V.T)
           if np.isfinite(z) and 1e-12 < abs(z) < 1 - 1e-8]
    return out, w


def run(mode, m, M=80, tail=400):
    c = paper_c(mode, m, DEFAULT_WEIGHT)
    Wr, aff = zg_rows(mode, m, c, M)
    beta, Wd, k0 = blocks(Wr, M, c)
    modes, allw = decaying_modes(beta, Wd)
    ws = sorted(abs(z) for z, _ in modes)
    zs = [z for z, _ in modes]
    sep = min((abs(a - b) for i, a in enumerate(zs) for b in zs[i + 1:]), default=np.inf)
    if sep < 1e-6:
        # a repeated root may be defective: the tails would then need polynomial-times-exponential
        # (generalized) modes, which this script does not build, so no verdict is given
        print(f"{mode:8s} m={m} c={c}: INCONCLUSIVE - decaying roots closer than 1e-6 "
              f"(min separation {sep:.1e}); generalized modes not included")
        return None, None
    P = k0 + Wd + 2                                   # free prefix blocks
    L = P + tail                                      # truncation of the sequences (tails decay)
    cols = []
    for j in range(P):                                # prefix unit vectors
        for comp in range(2):
            u = np.zeros(2 * L, dtype=complex)
            u[2 * j + comp] = 1.0
            cols.append(u)
    for z, v in modes:                                # decaying tails, starting at block P
        u = np.zeros(2 * L, dtype=complex)
        for j in range(P, L):
            u[2 * j: 2 * j + 2] = z ** (j - P) * v
        cols.append(u)
    C = np.array(cols).T
    Q, _ = np.linalg.qr(C)                            # orthonormal in the l^2 norm of the sequence
    nr = P + Wd                                       # row blocks that can be non-zero on C
    Wfull = np.zeros((2 * nr, 2 * L), dtype=complex)
    Wfull[:, : 2 * M] = Wr[: 2 * nr]
    for k in range(nr):                               # rows beyond the finite window: Toeplitz
        for d, b in beta.items():
            if M <= k + d < L:
                Wfull[2 * k: 2 * k + 2, 2 * (k + d): 2 * (k + d) + 2] = b
    # check: rows k >= nr vanish on the tails (recurrence), up to the truncation
    res = 0.0
    for k in range(nr, nr + 10):
        r = np.zeros((2, 2 * L), dtype=complex)
        for d, b in beta.items():
            if 0 <= k + d < L:
                r[:, 2 * (k + d): 2 * (k + d) + 2] = b
        res = max(res, np.abs(r @ C[:, 2 * P:]).max() if len(modes) else 0.0)
    s = np.linalg.svd(Wfull @ Q, compute_uv=False)
    dim = C.shape[1]
    rank = int(np.sum(s > 1e-10 * s[0]))
    print(f"{mode:8s} m={m} c={c}: affine columns {aff:.1e}; blocks |d| <= {Wd} (outside the band "
          f"{blocks.outside:.1e}), end rows k < {k0}; "
          f"decaying roots d = {len(modes)}, all simple (min separation {sep:.2g}; |w| = "
          + ", ".join(f"{x:.3g}" for x in ws) + "); "
          f"prefix {P} blocks; candidate dim {dim}, rank {rank}; "
          f"sigma_min {s[-1]:.3g} (sigma_max {s[0]:.3g}); recurrence residual on tails {res:.1e}")
    return rank == dim, s[-1]


def main():
    ok = True
    inconclusive = False
    for mode, m in CONFIGS:
        full, _ = run(mode, m)
        if full is None:
            inconclusive = True
        else:
            ok &= full
    print("all injective (full column rank):", "INCONCLUSIVE" if inconclusive else ok)


if __name__ == "__main__":
    sys.exit(main())
