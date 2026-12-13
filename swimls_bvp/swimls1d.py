"""SWIMLS1D: 1-D SWIMLS with exact first and second derivatives.

The evaluator lives in public-hermite-birkhoff (`hbmls.SWIMLS1D`); it was moved there from
this file unchanged apart from an optional compactly supported weight (weight="bump"). This
module re-exports it. The submodule `external/public-hermite-birkhoff` must be checked out
(`git clone --recursive`, or `git submodule update --init`).
"""
from . import _hbmls

try:
    from hbmls.swimls1d import SWIMLS1D  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError(_hbmls.MISSING) from exc

__all__ = ["SWIMLS1D"]
