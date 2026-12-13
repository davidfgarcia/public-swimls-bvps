"""Test problems with known solutions (right-hand sides built symbolically)."""
import numpy as np
import sympy as sp

from .bvp import BVP

_x = sp.symbols("x")


def manufactured(y_expr, p_expr, q_expr, r_expr, a, b, bc_a=(1, 0), bc_b=(1, 0)):
    """BVP whose exact solution is y_expr; bc_* = (alpha, beta), gamma computed."""
    dy, d2y = sp.diff(y_expr, _x), sp.diff(y_expr, _x, 2)
    f_expr = sp.simplify(p_expr * d2y + q_expr * dy + r_expr * y_expr)
    lam = lambda e: np.vectorize(sp.lambdify(_x, e, "numpy"), otypes=[float])
    p, q, r, f = (lam(e) for e in (p_expr, q_expr, r_expr, f_expr))
    Y, DY, D2Y = lam(y_expr), lam(dy), lam(d2y)
    g1 = float(bc_a[0] * y_expr.subs(_x, a) + bc_a[1] * dy.subs(_x, a))
    g2 = float(bc_b[0] * y_expr.subs(_x, b) + bc_b[1] * dy.subs(_x, b))
    scal = lambda F: (lambda t: float(F(t)))
    return BVP(scal(p), scal(q), scal(r), scal(f), a, b,
               (bc_a[0], bc_a[1], g1), (bc_b[0], bc_b[1], g2),
               exact=lambda t: (Y(t), DY(t), D2Y(t)))


def problem_robin():
    """(1 + x) y'' + x y' - 2 y = f on [0, 1],  y - y'(0) = g1,  y + y'(1) = g2,
    exact y = e^x sin(3x).  Variable coefficients and Robin conditions at both ends."""
    return manufactured(sp.exp(_x) * sp.sin(3 * _x), 1 + _x, _x, sp.Integer(-2), 0.0, 1.0,
                        bc_a=(1, -1), bc_b=(1, 1))


def problem_layer(eps=0.05):
    """-eps y'' + y = f on [0, 1] with Dirichlet conditions, exact solution with
    boundary layers: y = (e^{-x/s} + e^{-(1-x)/s}) / (1 + e^{-1/s}) + cos(pi x), s = sqrt(eps)."""
    s = sp.sqrt(sp.Rational(eps).limit_denominator(10**6))
    y = (sp.exp(-_x / s) + sp.exp(-(1 - _x) / s)) / (1 + sp.exp(-1 / s)) + sp.cos(sp.pi * _x)
    return manufactured(y, -s**2, sp.Integer(0), sp.Integer(1), 0.0, 1.0)
