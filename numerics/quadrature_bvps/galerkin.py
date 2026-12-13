"""Galerkin solvers on the SWIMLS Hermite trial space, for the quadrature study.

Same problem, unknowns and boundary rows as the collocation solvers in bvp.py:

    p(x) y'' + q(x) y' + r(x) y = f(x),   a1 y(a) + b1 y'(a) = g1,  a2 y(b) + b2 y'(b) = g2,
    u = sum_k z_k phi_k,   z = [y_1, y'_1, ..., y_n, y'_n].

Two discrete forms, both tested with the SWIMLS shape functions phi_j:

  * "weak"   (integrated by parts, the usual variational form)
        sum_q w_q [ -p u' v' + (q - p') u' v + r u v ] + p(b) u'(b) v(b) - p(a) u'(a) v(a)
          = sum_q w_q f v
    The boundary terms use the nodal unknowns y'(a), y'(b) directly (SWIMLS interpolates
    them).  This form equals the strong one only if the quadrature integrates (p u' v)'
    exactly - the discrete integration-by-parts identity.

  * "strong" (weighted residual, no integration by parts)
        sum_q w_q (p u'' + q u' + r u - f) v = 0
    If the exact solution lies in the trial space it satisfies these equations for ANY
    quadrature, because its residual vanishes pointwise.

  * "vci"    the weak form with variationally consistent test-function derivatives in the
             stiffness term (vci_derivatives): the discrete integration-by-parts identity
             is enforced for polynomials up to degree vci_degree (default m).

With exact integration the forms are identical.  Two test functions are dropped and
replaced by the boundary rows: those of y'(a), y'(b) when b1, b2 != 0 (Robin), those of
y(a), y(b) for Dirichlet conditions.

Quadrature: Gauss-Legendre with G points on each cell of a partition of [a, b].
`cells="aligned"` uses the node intervals; `cells="offset"` shifts the partition by a
fraction of h so no cell boundary meets a node.
"""
from __future__ import annotations

import numpy as np

from swimls_bvp.bvp import Solution, _bc_rows
from swimls_bvp.swimls1d import SWIMLS1D


def cell_partition(nodes, cells="aligned", shift=0.3):
    a, b = nodes[0], nodes[-1]
    if cells == "aligned":
        return np.asarray(nodes, dtype=float)
    h = np.max(np.diff(nodes))
    inner = np.arange(a + shift * h, b, h)
    return np.concatenate([[a], inner[inner < b - 1e-12 * h], [b]])


def gauss_rule(edges, G):
    s, w = np.polynomial.legendre.leggauss(G)
    left, right = edges[:-1], edges[1:]
    half = (right - left)[:, None] / 2
    X = (left[:, None] + half * (s[None, :] + 1)).ravel()
    W = (half * w[None, :]).ravel()
    return X, W


class ShapeCache:
    """phi, phi', phi'' at quadrature points, computed once per point."""

    def __init__(self, op):
        self.op, self.store = op, {}

    def __call__(self, X):
        out = np.empty((3, len(X), self.op.R))
        for k, x in enumerate(X):
            key = float(x)
            if key not in self.store:
                self.store[key] = np.array(self.op.phi(x))
            out[:, k] = self.store[key]
        return out


def vci_derivatives(op, X, W, P0, P1, K, support_tol=0.0):
    """Variationally consistent test-function derivatives (Chen, Hillman & Rueter 2013).

    For every test function v_j, the derivative used in the stiffness term is corrected,
        v~_j' = v_j' + sum_l eta_jl t^l   on the support of v_j,   t = (x - x_j) / L_j,
    so that the discrete integration-by-parts identity
        sum_q w [ v~_j' g + v_j g' ] = [g v_j]_a^b
    holds for every polynomial g of degree <= K.  eta_j solves a (K+1) x (K+1) Gram
    system on the support (the points where v_j or v_j' is nonzero; SWIMLS1D drops far
    rows exactly, so the support is finite).  Boundary values: v_j(a) = 1 for the y(a)
    test and 0 otherwise (interpolation), likewise at b.
    """
    a, b = op.nodes[0], op.nodes[-1]
    n = len(op.nodes)
    P1t = P1.copy()
    ls = np.arange(K + 1)
    for j in range(op.R):
        v0, v1 = np.abs(P0[:, j]), np.abs(P1[:, j])
        if not (v0.any() or v1.any()):
            continue
        mask = (v0 > support_tol * v0.max()) | (v1 > support_tol * v1.max())
        xj = op.nodes[op.row_node[j]]
        Xs, Ws = X[mask], W[mask]
        L = np.max(np.abs(Xs - xj))
        t = (Xs - xj) / L
        T = t[:, None] ** ls[None, :]                                   # g_l
        dT = np.where(ls > 0, ls * t[:, None] ** np.maximum(ls - 1, 0), 0.0) / L  # g_l'
        bnd = np.zeros(K + 1)
        if j == op.index(n - 1, 0):
            bnd += ((b - xj) / L) ** ls
        if j == op.index(0, 0):
            bnd -= ((a - xj) / L) ** ls
        rhs = bnd - (Ws * P0[mask, j]) @ dT - (Ws * P1[mask, j]) @ T
        eta = np.linalg.solve((T * Ws[:, None]).T @ T, rhs)
        P1t[mask, j] += T @ eta
    return P1t


def solve_galerkin(prob, nodes, form="weak", degree=4, alpha=2, c_delta=2.0,
                   G=4, cells="aligned", shift=0.3, dp=None, cache=None, vci_degree=None,
                   vci_support_tol=0.0):
    nodes = np.asarray(nodes, dtype=float)
    n = len(nodes)
    h = np.max(np.diff(nodes))
    op = cache.op if cache is not None else SWIMLS1D(nodes, (0, 1), degree, alpha, c_delta * h)
    cache = cache or ShapeCache(op)

    X, W = gauss_rule(cell_partition(nodes, cells, shift), G)
    if np.min(np.abs(X[:, None] - nodes[None, :])) < 1e-10 * h:
        raise ValueError("quadrature point on a node")
    P0, P1, P2 = cache(X)
    p = np.array([prob.p(x) for x in X])
    q = np.array([prob.q(x) for x in X])
    r = np.array([prob.r(x) for x in X])
    f = np.array([prob.f(x) for x in X])
    rhs = (W * f) @ P0                       # (R,)

    if form == "strong":
        Lphi = p[:, None] * P2 + q[:, None] * P1 + r[:, None] * P0
        A = (W[:, None] * P0).T @ Lphi       # A[j, k] = sum w v_j (L phi_k)
    elif form in ("weak", "vci"):
        dpv = np.array([dp(x) for x in X])
        # "vci": corrected test derivatives in the stiffness term only (default K = m)
        P1v = P1 if form == "weak" else vci_derivatives(
            op, X, W, P0, P1, op.degree if vci_degree is None else vci_degree,
            vci_support_tol)
        A = -(W[:, None] * p[:, None] * P1v).T @ P1 \
            + (W[:, None] * P0).T @ ((q - dpv)[:, None] * P1) \
            + (W[:, None] * P0).T @ (r[:, None] * P0)
        # boundary terms p u' v |_a^b; v(a) = 1 only for the y(a) test (interpolation)
        A[op.index(0, 0), op.index(0, 1)] -= prob.p(nodes[0])
        A[op.index(n - 1, 0), op.index(n - 1, 1)] += prob.p(nodes[-1])
    else:
        raise ValueError(form)

    # drop the two tests replaced by boundary rows
    drop = []
    for i, (a1, b1, _) in ((0, prob.bc_a), (n - 1, prob.bc_b)):
        drop.append(op.index(i, 1) if b1 != 0 else op.index(i, 0))
    keep = np.setdiff1d(np.arange(op.R), drop)
    C, d = _bc_rows(prob, n)
    K = np.vstack([C, A[keep]])
    z = np.linalg.solve(K, np.concatenate([d, rhs[keep]]))

    sol = Solution(nodes, z, lambda Xe: op.evaluate(Xe, z), np.linalg.cond(K))
    sol.op, sol.data, sol.cache = op, z, cache
    return sol
