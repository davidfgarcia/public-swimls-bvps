[![DOI](https://zenodo.org/badge/github/1488033427.svg)](https://doi.org/10.5281/zenodo.25169592)

# public-swimls-bvps

SWIMLS collocation for boundary value problems: the code and the experiments behind the paper
*Collocation with singular-weight moving least squares for boundary value problems:
parity, stability and resonances* (D. Figueiras-Garcia, 2026).

The trial space is singular-weight interpolating moving least squares (SWIMLS) with
Hermite-Birkhoff data; its evaluators come from the library `hbmls` of
[public-hermite-birkhoff](https://github.com/davidfgarcia/public-hermite-birkhoff) (release v0.2.3), included as a git submodule.

The repository has two parts, matching the paper's two kinds of source tag:

- `swimls_bvp/`, `experiments/`, `tests/`, `results/`: the method itself (1-D and 2-D SWIMLS
  collocation, the unit-grid symbol and the finite-interval stability tools) and the experiments
  behind the tags `E<k>` (table below).
- `numerics/`: the comparisons behind the tags `Q-E<k>`: Galerkin discretizations on the same
  trial space, sparse 1-D, 2-D and 3-D collocation solvers, finite element and orthogonal spline
  collocation baselines, and the scripts that build the paper's tables and figures. Its own
  `numerics/README.md` has the table "paper item -> Q-E tag -> script -> output", provenance and
  reproducibility notes. In `numerics/`, the experiment `experiments/e<k>_*.py` is the paper's Q-E<k>.

## Releases

The code as used in version 1 of the paper (arXiv v1) is release **arxiv-v1** of this repository,
tagged when the paper was submitted;
that tag is never moved, and a corrected paper version comes with a new tag. Release arxiv-v1 pins
release v0.2.3 of public-hermite-birkhoff. The main branch may move on, but only through new tagged
releases, each naming the paper version it accompanies.

## Install

    git clone --recursive --branch arxiv-v1 https://github.com/davidfgarcia/public-swimls-bvps
    cd public-swimls-bvps
    python3 -m pip install -r requirements.txt

If you cloned without `--recursive`, run `git submodule update --init`.

`numerics/` needs more (see `numerics/requirements.txt`): numba, scikit-fem and scikit-sparse, and,
for Q-E12 only, NGSolve. scikit-sparse needs the SuiteSparse library, which pip cannot install by
itself; install it from the system first:

    sudo apt install libsuitesparse-dev        # Debian/Ubuntu
    brew install suite-sparse                  # macOS (Homebrew)
    python3 -m pip install -r numerics/requirements.txt
    python3 -m pip install ngsolve             # optional, Q-E12 only

With conda, `conda install -c conda-forge scikit-sparse ngsolve` brings SuiteSparse with it.

## Run

From the repository root, for the method and the `E<k>` experiments:

    python3 -m pip install pytest && python3 -m pytest tests -q   # the checks of tests/test_core.py
    python3 -m experiments.e1_convergence           # any experiment

Each experiment writes its output to `results/` (a `.csv` with the data and/or a `.log` with the
printed tables) and states its run time in its docstring.
The paper's default weight is the compact bump. Its Gaussian-weight remarks come from E12, E15 and E18
run with `SWIMLS_WEIGHT=gauss` (e.g. `SWIMLS_WEIGHT=gauss python3 -m experiments.e12_boundary_closures`),
which write `results/<experiment>_gauss.*` next to the default outputs (about three minutes in all).

From inside `numerics/` (required: its package finds `swimls_bvp` by adding the repository root
to Python's path, so it is run as modules from that folder, not installed):

    cd numerics
    for t in tests/test_*.py; do python3 -m tests.$(basename $t .py) || break; done
    python3 -m experiments.e6_error_vs_work_2d      # any Q-E experiment (see numerics/README.md)
    python3 -m paper2.build_all                     # rebuild the paper's tables and figures

## Paper item -> script -> output

The paper tags every number with its source; tags `E<k>` refer to this repository.

| Tag | What it computes | Script | Output |
|---|---|---|---|
| E1 | convergence of SWIMLS collocation for second-order BVPs | `experiments/e1_convergence.py` | `results/e1_convergence.csv`, `results/e1_convergence.log` |
| E2 | does the embedded scheme satisfy the ODE at the nodes? | `experiments/e2_ode_at_nodes.py` | `results/e2_ode_at_nodes.csv`, `results/e2_ode_at_nodes.log` |
| E3 | is the ~1e-10 error floor a precision artefact? | `experiments/e3_precision.py` | `results/e3_precision.csv`, `results/e3_precision.log` |
| E4 | where the observed order 2*floor(m/2) comes from | `experiments/e4_order_pattern.py` | `results/e4_order_pattern.csv`, `results/e4_order_pattern.log` |
| E7 | parity test of the 2*floor(m/2) order (asymmetric collocation points) | `experiments/e7_asymmetric_points.py` | `results/e7_asymmetric_points.csv`, `results/e7_asymmetric_points.log` |
| E8 | numerical checks of every ingredient of the parity theorem | `experiments/e8_parity_proof_checks.py` | `results/e8_parity_proof_checks.csv`, `results/e8_parity_proof_checks.log` |
| E10 | Fourier-symbol stability and the embedded instability | `experiments/e10_symbol_stability.py` | `results/e10_symbol_stability.csv`, `results/e10_symbol_stability.log` |
| E12 | boundary closures that avoid the boundary modes of E10 | `experiments/e12_boundary_closures.py` | `results/e12_boundary_closures.csv`, `results/e12_boundary_closures.log`, `results/e12_boundary_closures_gauss.csv`, `results/e12_boundary_closures_gauss.log` |
| E13 | boundary modes as spurious symbol roots (normal-mode picture) | `experiments/e13_boundary_modes.py` | `results/e13_boundary_modes.csv`, `results/e13_boundary_modes.log` |
| E14 | what makes the errors grow past the precision floor | `experiments/e14_floor_growth.py` | `results/e14_floor_growth.csv`, `results/e14_floor_growth.log` |
| E15 | does the even-m extra order survive on non-uniform meshes? | `experiments/e15_nonuniform_meshes.py` | `results/e15_nonuniform_meshes.csv`, `results/e15_nonuniform_meshes.log`, `results/e15_nonuniform_meshes_gauss.csv`, `results/e15_nonuniform_meshes_gauss.log` |
| E18 | constant-mode criterion: sign facts, the theta = pi analogue, safe pairs | `experiments/e18_constant_mode_criterion.py` | `results/e18_constant_mode_criterion.csv`, `results/e18_constant_mode_criterion.log`, `results/e18_constant_mode_criterion_gauss.csv`, `results/e18_constant_mode_criterion_gauss.log` |
| E19 | stability on a finite interval: the factorization A = diag(I, B') D | `experiments/e19_finite_interval_stability.py` | `results/e19_finite_interval_stability.csv`, `results/e19_finite_interval_stability.log` |
| E21 | the paper's support table for the 1-D bump weight | `experiments/e21_support_table.py` | `results/e21_support_table.csv`, `results/e21_support_table.log` |
| E22 | real-axis resonance bands for the paper's supports | `experiments/e22_resonance_bands.py` | `results/e22_resonance_bands.csv`, `results/e22_resonance_bands.log`, `results/e22d_layer_solves.csv`, `results/e22d_layer_solves.log` |
| E23 | rectangular (least-squares) closures against the index obstruction | `experiments/e23_rectangular_closures.py` | `results/e23_rectangular_closures.log` |
| E24 | the paper's supports on non-uniform meshes | `experiments/e24_nonuniform_supports.py` | `results/e24_nonuniform_supports.csv`, `results/e24_nonuniform_supports.log` |
| E25 | one-step deferred correction with the parity theorem's leading term | `experiments/e25_deferred_correction.py` | `results/e25_deferred_correction.csv`, `results/e25_deferred_correction.log` |
| E31 | injectivity of the half-line operator on interval differences (no boundary row) | `experiments/e31_half_line_injectivity.py` | `results/e31_half_line_injectivity.log` |
| E32 | winding number over point pairs, certified by constant-term dominance (interval arithmetic) | `experiments/e32_interval_certificate.py, e32_winding_by_dominance.py` | `results/e32_interval_certificate.csv`, `results/e32_interval_certificate.log`, `results/e32_winding_by_dominance.csv`, `results/e32_winding_by_dominance.log` |
| E28 | Shepard-Taylor collocation baseline in 1-D | `experiments/e28_shepard_taylor_1d.py` | `results/e28_shepard_taylor_1d.log` |
| E30 | Shepard-Taylor collocation baseline in 2-D (square) | `experiments/e30_shepard_taylor_2d_final.py` | `results/e30_shepard_taylor_2d_final.log` |

## Reproducibility

The outputs in `results/` are those of the runs reported in the paper (in the `.log` files, absolute
paths of the machine that ran them were made relative to the repository). Results are deterministic
up to floating-point rounding; on another machine or BLAS, digits below about 1e-12 relative may
differ. See "Regenerated in a clean copy" below for which outputs were re-run and compared before
release.

### Regenerated in a clean copy

Before release, every experiment in the table above (including E22 with `--part-d`, which writes
`e22d_layer_solves.*`) was re-run from a fresh `--recursive` clone of this repository in a new
virtual environment installed from `requirements.txt` (Python 3.13, NumPy 2.5, SciPy 1.18, mpmath
1.3, SymPy 1.14), and the tests passed (11 of 11). Every `.csv` came out byte-identical to the one
in `results/`, and every `.log` identical apart from the run times. The slowest runs take about
eight minutes each (E14, E30) on a laptop-class machine.

For `numerics/`, in the same kind of clean environment (plus SuiteSparse from the system): its 8
test modules pass, and `python3 -m paper2.build_all` rebuilds every table in
`numerics/results/paper2/` byte-identical. The four figure PDFs rebuild with the same data and
look the same, but their bytes depend on the platform's text rendering (they are byte-identical on
the macOS machine that produced the paper's copies, not on Linux).

## License

PolyForm Noncommercial License 1.0.0 (see `LICENSE`).
