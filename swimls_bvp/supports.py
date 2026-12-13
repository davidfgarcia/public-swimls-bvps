"""The paper's 1-D support sizes for the bump weight (E21).

The ends need |D| * ceil(s1 + c) >= m + 1 data inside the one-sided support of the first
collocation point s1 of the end interval (|D| = 2 Hermite, 3 embedded). This end count predicts
the first working c exactly for both variants and m = 3..8 at Gauss points (E21). The table is
the smallest c on a 0.25 grid meeting it, one step more where that costs more than 3x in
accuracy (embedded m = 5, 7).
"""
import math
import os

# The paper's default is the compact bump. SWIMLS_WEIGHT=gauss selects the Gaussian-damped weight of
# the paper's Gaussian-weight remarks (E12, E15, E18); those runs write *_gauss result files.
DEFAULT_WEIGHT = os.environ.get("SWIMLS_WEIGHT", "bump")
if DEFAULT_WEIGHT not in ("bump", "gauss"):
    raise ValueError(f"SWIMLS_WEIGHT must be 'bump' or 'gauss', not {DEFAULT_WEIGHT!r}")
RESULTS_SUFFIX = "" if DEFAULT_WEIGHT == "bump" else "_" + DEFAULT_WEIGHT
GAUSS_S1 = 0.5 - 0.5 / math.sqrt(3.0)

PAPER_C = {
    ("hermite", 3): 1.25, ("hermite", 4): 2.0, ("hermite", 5): 2.0,
    ("hermite", 6): 3.0, ("hermite", 7): 3.0, ("hermite", 8): 4.0,
    ("embedded", 3): 1.25, ("embedded", 4): 1.25, ("embedded", 5): 1.5,
    ("embedded", 6): 2.0, ("embedded", 7): 2.25, ("embedded", 8): 2.0,
}
GAUSSIAN_C = 2.0          # the Gaussian-damped weight (comparison runs only)


def n_data(mode):
    return 3 if mode == "embedded" else 2


def end_count_ok(mode, m, c, s1=GAUSS_S1):
    """The necessary end condition |D| * ceil(s1 + c) >= m + 1 (s1 + c not an integer)."""
    return n_data(mode) * math.ceil(s1 + c) >= m + 1


def end_count_c(mode, m, s1=GAUSS_S1, step=0.25, start=1.25):
    """Smallest c on the grid start + k*step that meets the end count."""
    c = start
    while not end_count_ok(mode, m, c, s1):
        c += step
    return c


def paper_c(mode, m, weight=DEFAULT_WEIGHT):
    """The support c = delta/h used in the paper for this variant and degree."""
    if weight == "gauss":
        return GAUSSIAN_C
    try:
        return PAPER_C[(mode, m)]
    except KeyError:
        return end_count_c(mode, m)
