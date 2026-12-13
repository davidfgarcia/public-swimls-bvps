"""Fourier symbol of SWIMLS collocation on the infinite uniform grid.

Model operator with constant coefficients, scaled by h^2/p:
    Phi'' + nu Phi' + lam Phi,      nu = q h / p,   lam = r h^2 / p.
Unknowns per node: y_j and b_j = h y'_j.  For the embedded variant the ODE-defined slot
is h^2 y''_j = -nu b_j - lam y_j (homogeneous equation).  Two collocation points s_1, s_2
in each unit interval.

A Fourier mode (y_j, b_j) = (a, b) e^{i theta j} produces at the collocation points of
interval 0 the residual S(theta) (a, b)^T, with the 2x2 symbol
    S_{k,0}(theta) = sum_j T_0(s_k - j) e^{i theta j}   (+ embedded: - lam T_2)
    S_{k,1}(theta) = sum_j T_1(s_k - j) e^{i theta j}   (+ embedded: - nu  T_2)
where T_q = Phi_q'' + nu Phi_q' + lam Phi_q.
"""
from __future__ import annotations

import numpy as np

from .supports import DEFAULT_WEIGHT, paper_c
from .swimls1d import SWIMLS1D

VARIANTS = {"hermite": ((0, 1), 2), "embedded": ((0, 1, 2), 4)}


class UnitSymbol:
    """Shape-function tables at the collocation points of the unit grid {-J..J}."""

    def __init__(self, mode, m, pts, c_delta=None, J=20, alpha=None, weight=None):
        weight = weight or DEFAULT_WEIGHT
        if c_delta is None:
            c_delta = paper_c(mode, m, weight)
        self.c_delta, self.weight = c_delta, weight
        orders, a0 = VARIANTS[mode]
        self.mode, self.m, self.orders = mode, m, orders
        self.pts = np.asarray(pts, dtype=float)
        nodes = np.arange(-J, J + 1, dtype=float)
        self.j = nodes
        op = SWIMLS1D(nodes, orders, m, alpha or a0, c_delta, cutoff=0.0, weight=weight)
        K = len(orders)
        # tab[r][k, q, j] = Phi_q^(r)(s_k - j)
        self.tab = np.zeros((3, len(self.pts), K, len(nodes)))
        for k, s in enumerate(self.pts):
            ph = op.phi(s)
            for r in range(3):
                self.tab[r, k] = ph[r].reshape(len(nodes), K).T

    def matrix(self, theta, lam=0.0, nu=0.0):
        """2x2 symbol S(theta) for the scaled operator d2 + nu d + lam."""
        ph = np.exp(1j * theta * self.j)
        T = self.tab[2] + nu * self.tab[1] + lam * self.tab[0]          # (k, q, j)
        Tq = T @ ph                                                     # (k, q)
        S = np.zeros((len(self.pts), 2), dtype=complex)
        S[:, 0] = Tq[:, 0]
        S[:, 1] = Tq[:, 1]
        if self.mode == "embedded":
            S[:, 0] += -lam * Tq[:, 2]
            S[:, 1] += -nu * Tq[:, 2]
        return S

    def patterns(self):
        """E(s_k), O(s_k): even and odd patterns of the parity theorem (nu = lam = 0)."""
        O = self.tab[2, :, 1, :].sum(axis=1)                 # psi'' : slopes 1
        if self.mode == "embedded":
            E = 1.0 - self.tab[2, :, 2, :].sum(axis=1)       # 1 - chi''
        else:
            E = np.ones(len(self.pts))
        return E, O


def stability_margin(us: UnitSymbol, lam, nu=0.0, thetas=None):
    """min over theta of |det S_lam(theta)| / (theta^2 + |lam|): bounded below <=> stable
    (see the paper); returns (margin, theta at the minimum).

    theta = 0 is included whenever lam != 0: at finite lam the symbol can be
    singular exactly there (the constant mode), which a grid starting at
    theta = 1e-3 misses.  At lam = 0, theta = 0 is the smooth double root and is excluded."""
    if thetas is None:
        thetas = np.linspace(0.0, np.pi, 2001)
    thetas = np.asarray(thetas, dtype=float)
    if lam == 0:
        thetas = thetas[thetas > 0]
    elif not np.any(thetas == 0):
        thetas = np.concatenate([[0.0], thetas])
    vals = np.array([abs(np.linalg.det(us.matrix(t, lam, nu))) / (t * t + abs(lam))
                     for t in thetas])
    i = int(np.argmin(vals))
    return vals[i], thetas[i]


def real_axis_crossings(us: UnitSymbol, lams, nu=0.0):
    """lam values where det S_lam(theta) changes sign at theta = 0 or theta = pi.

    At these two angles the symbol has real determinant (for nu = 0), so it can pass
    exactly through zero at an isolated lam*: an interior resonance.  A
    margin sampled on a lam grid only shows small values near lam*; a sign change between
    neighbouring lam values brackets it.  Returns a list of (theta, lam*) with lam* refined
    by bisection."""
    from scipy.optimize import brentq
    lams = np.sort(np.asarray(lams, dtype=float))
    out = []
    for theta in (0.0, np.pi):
        f = lambda lam: np.linalg.det(us.matrix(theta, lam, nu)).real
        vals = np.array([f(l) for l in lams])
        for i in range(len(lams) - 1):
            if vals[i] == 0.0:
                out.append((theta, lams[i]))
            elif vals[i] * vals[i + 1] < 0:
                out.append((theta, brentq(f, lams[i], lams[i + 1], xtol=1e-12)))
    return out
