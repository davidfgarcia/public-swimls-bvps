"""SWIMLS2D: 2-D SWIMLS with exact gradient and Hessian.

The evaluator lives in public-hermite-birkhoff (`hbmls.SWIMLS2D`); it was moved there
from this file unchanged apart from an optional compactly supported weight (weight="bump").
This module re-exports it together with its helpers.
"""
from . import _hbmls

try:
    from hbmls.swimls2d import SWIMLS2D, SYMBOLS, exponents, falling  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError(_hbmls.MISSING) from exc

__all__ = ["SWIMLS2D", "SYMBOLS", "exponents", "falling"]
