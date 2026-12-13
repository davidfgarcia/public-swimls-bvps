"""Numerics of the paper: Galerkin discretizations, sparse 1-D/2-D/3-D collocation solvers and baselines.

Puts the parent repository on the import path, so `swimls_bvp` (the SWIMLS operator, the BVP container and the
collocation solvers) can be imported directly.  Run everything from numerics/ (python3 -m experiments.<name>).
"""
import sys
from pathlib import Path

_PARENT = Path(__file__).resolve().parents[2]
if str(_PARENT) not in sys.path:
    sys.path.append(str(_PARENT))  # appended: the parent's `experiments` and `tests` must not shadow ours
