# numerics/ – Galerkin discretizations, 2-D and 3-D solvers and comparisons on the SWIMLS trial space

The numerical comparisons of the paper (tags Q-E*k*): code, experiments and stored data. This folder is
self-contained apart from the package `swimls_bvp` of this repository, which `quadrature_bvps/__init__.py`
puts on the import path.

The SWIMLS collocation method itself (1-D and 2-D solvers, the theory checks of the paper) is the package
`swimls_bvp` of this repository; it uses the SWIMLS library `hbmls` of public-hermite-birkhoff (submodule
`external/public-hermite-birkhoff`). This folder adds what the comparisons need: Galerkin discretizations (weak,
strong and with variationally consistent integration) on the same trial space, sparse 1-D, 2-D and 3-D
collocation solvers, finite element and orthogonal spline collocation baselines, the experiments and their
raw data.

All SWIMLS runs use the singular weight times a compactly supported C∞ bump, except where a script
says otherwise: Q-E1 to Q-E3, and the Gaussian series of Q-E6, Q-E6b and Q-E6c, kept as comparisons.

## Contents
- `quadrature_bvps/` – the solvers: Galerkin on the SWIMLS trial space (`galerkin.py` dense,
  `sparse1d.py` sparse 1-D collocation, strong and weak forms, VCI), the 2-D row-mode evaluator and
  sparse least-squares collocation (`rows2d.py`, compiled `rows2d_numba.py`, `sparse2d.py`,
  `general2d.py`), strong-form Galerkin in 2-D (`strong2d.py`), 3-D collocation (`swimls3d.py`), and the
  baselines (`baselines2d.py`: compact 9-point finite differences, isoparametric P2/P3 elements;
  `osc1d.py`: orthogonal spline collocation).
- `tests/` – correctness checks.
- `experiments/` – one script per experiment (`eK_*.py` = Q-E*K*).
- `paper2/` – the scripts that build the paper's tables and figures from `results/` (`python3 -m paper2.build_all`
  rebuilds them all in seconds; copies used by the paper are in `../paper/quadrature/`).
- `results/` – raw data (CSV, logs); `results/paper2/` – the tables (`.tex` with a `.csv` of the
  unrounded values) and figures (PDF) as used in the paper.
- `figures/` – figures of Q-E1 to Q-E3.

## Use
Work from this folder: `cd numerics`. Extra requirements beyond the repository's: `pip install -r requirements.txt`
(scikit-sparse needs SuiteSparse installed first). Tests: `for t in tests/test_*.py; do python3 -m tests.$(basename $t .py) || break; done`.
Experiments: `python3 -m experiments.<name>`; they write to `results/`.

## Paper items and the scripts that produce them
| paper | tag | script | output |
|---|---|---|---|
| Galerkin vs collocation across quadrature orders (1-D, Gaussian weight) | Q-E1 | `experiments/e1_galerkin_quadrature.py`, `plot_e1.py`, `summarize_e1.py` | `results/e1_galerkin_quadrature.*`, `figures/e1_*` |
| Error versus work, 1-D, Gaussian weight | Q-E2 | `experiments/e2_error_vs_work.py`, `plot_e2.py` | `results/e2_error_vs_work.*`, `figures/e2_*` |
| Variationally consistent integration (VCI), 1-D, Gaussian weight | Q-E3 | `experiments/e3_vci.py`, `plot_e3.py` | `results/e3_vci*`, `figures/e3_*` |
| Figure: 2-D error versus time and versus unknowns (square, disk; FD and P2/P3 FEM); Shepard–Taylor table, collocation rows | Q-E6 | `experiments/e6_error_vs_work_2d.py` (variants `gauss`, `compact`, `disk-tensor`); figure `paper2/fig_error_vs_work_2d.py` | `results/e6_error_vs_work_2d*`; `results/paper2/fig_error_vs_{time,unknowns}_2d.pdf` |
| Table: placement sensitivity on the disk | Q-E6b, Q-E6c | `experiments/e6b_placement_disk.py`, `e6c_offsets.py`; table `paper2/tab_placement.py` | `results/e6b_placement_disk.*`, `results/e6c_offsets.log`; `results/paper2/tab_placement.*` |
| Table: strong-form Galerkin vs collocation on the square | Q-E7d, Q-E7, Q-E6 | `experiments/e7d_single_c.py`, `e7_strong_galerkin_2d.py`; table `paper2/tab_galerkin_square.py` | `results/e7d_single_c.*`, `results/e7_strong_galerkin_2d*`; `results/paper2/tab_galerkin_square.*` |
| Table: the boundary rule and the strong form | Q-E7c | `experiments/e7c_rule_and_galerkin.py`; table `paper2/tab_galerkin_rule.py` | `results/e7c_rule_and_galerkin.log`; `results/paper2/tab_galerkin_rule.*` |
| Table: strong-form Galerkin on the disk | Q-E7b, Q-E6 | `experiments/e7b_strong_galerkin_disk.py`; table `paper2/tab_galerkin_disk.py`; why the 2.25h + rule row is dense: `experiments/e7b_density.py` (about 3 min) | `results/e7b_*`; `results/paper2/tab_galerkin_disk.*` |
| Table: 1-D collocation vs strong-form Galerkin, compact supports | Q-E8 | `experiments/e8_compact_1d.py`; table `paper2/tab_galerkin_1d.py` | `results/e8_compact_1d.*`; `results/paper2/tab_galerkin_1d.*` |
| Table: 1-D collocation with and without the boundary rule | Q-E9 | `experiments/e9_rule_1d.py`; table `paper2/tab_rule_1d.py` | `results/paper2/e9_rule_1d.*`, `results/paper2/tab_rule_1d.*` |
| Table and figure: 1-D SWIMLS collocation vs orthogonal spline collocation | Q-E10 | `experiments/e10_osc_1d.py`; `paper2/fig_osc_1d.py` | `results/paper2/e10_osc_1d.*`, `results/paper2/tab_osc_1d.*`, `results/paper2/fig_osc_1d*.pdf` |
| Table: embedded vs Hermite unknowns in 2-D | Q-E11 | `experiments/e11_embedded_2d.py`; table `paper2/tab_embedded_2d.py` | `results/paper2/e11_embedded_2d.*`, `results/paper2/tab_embedded_2d.*` |
| Table: tuned FEM (NGSolve, h- and p-versions) vs compiled SWIMLS on the disk | Q-E12 | `experiments/e12_tuned_fem.py` (needs `ngsolve`); table `paper2/tab_e12.py` | `results/e12_tuned_fem.{csv,log}`, `results/e12_machine.json`, `results/e12_numba_check.csv`, `results/e12_console.txt`; `results/paper2/tab_e12.tex` |
| Table: 3-D convergence demo, cube and ball | Q-E13 | `experiments/e13_3d.py`; table `paper2/tab_3d.py` | `results/e13_3d.*`; `results/paper2/tab_3d.*` |
| Table: 1-D weak-form Galerkin (Gauss, VCI) with the bump weight vs collocation | Q-E16 | `experiments/e16_weak_bump_1d.py`; table `paper2/tab_weak_bump_1d.py` | `results/e16_weak_bump_1d*`; `results/paper2/tab_weak_bump_1d.*` |

Not cited in the paper, but needed: `experiments/e4_sparse2d.py` defines the 2-D test problem (`F`, `U`,
`PROB`) imported by Q-E6, Q-E6b, Q-E6c, Q-E7, Q-E7c, Q-E7d, Q-E11 and `tests/test_general2d.py`. Its own run
checks the sparse solver against the dense one of `swimls_bvp` and reads `../results/e16_poisson_square.csv`
and `../results/e17_poisson_disk.csv`; its output is not part of the paper
and not included here.

## Running the experiments
Q-E6 has three variants, run separately:
```
python3 -m experiments.e6_error_vs_work_2d gauss          # Gaussian weight
python3 -m experiments.e6_error_vs_work_2d compact        # bump + boundary rule (the paper's setting)
python3 -m experiments.e6_error_vs_work_2d disk-tensor    # tensor bump on the disk
```
Most experiments run in minutes to an hour on a laptop; Q-E6, Q-E7, Q-E13 and Q-E16 take longer, and
Q-E13 needs about 6 GB of memory. The scripts are resumable (they skip runs already in their CSV), so
delete a CSV to recompute it. Q-E12 was run on one dedicated machine (`results/e12_machine.json`),
single-threaded:
```
pip install ngsolve
python3 -m experiments.e12_tuned_fem --quick     # a few minutes
python3 -m experiments.e12_tuned_fem             # the full run of the paper (hours)
```
Wall times depend on the machine and are reported for comparison between methods run on the same
machine only; most assemblies are Python (the compiled 2-D engine is used where stated).

Reproduction on another platform (BLAS, sparse solver build, operating system) gives the same discrete
systems (unknowns, rows, matrix non-zeros, supports, support growth). It does not give identical results in
three respects:
- errors: typically to many digits, but by up to about 3e-5 relative around 1e-6 for the Gaussian-weight and
  Galerkin runs (large condition numbers), and by up to a factor of about 2 near the rounding floor (below
  about 1e-9);
- the number of non-zeros of a sparse factor, which depends on the fill-reducing ordering of the solver build
  (differences of a few entries, or about 2 % for CHOLMOD);
- the H1-seminorm error `err_H1semi` of the 1-D runs, which sits at a noise floor near convergence; no table
  of the paper uses it.
Times to 1e-10 therefore carry that uncertainty on top of the machine's speed.

## Provenance of the stored results
The stored results were produced by earlier versions of this code (Linux cloud machine; Q-E12 on an Intel Mac,
`results/e12_machine.json`) and are those used in the paper. For this release every experiment was checked by
recomputing its smallest cases (all methods and variants the paper uses) with the code as released, on a clean
Linux installation, and comparing every deterministic quantity with the stored rows: they agree, up to the platform
differences listed above. In addition, the earlier versions that produced the files were rerun on the same machine:
their output is bit-identical to the released code's, so every difference from the stored values comes from the
platform, none from code changes. The larger cases were not recomputed; they come from the original runs.
The tables and figures in `results/paper2/` were regenerated from the stored data by `paper2/build_all.py`.

| tag | stored results | cases recomputed for this release |
|---|---|---|
| Q-E1 | `e1_galerkin_quadrature.csv` | n = 9, 17, 33; all forms, G, cell layouts, m = 4, 6 |
| Q-E2 | `e2_error_vs_work.csv` | n <= 33 |
| Q-E3 | `e3_vci_work.csv`, `e3_vci_scan.csv` | small n of the scan and of error vs work; same rule chosen |
| Q-E6 | `e6_error_vs_work_2d.csv`, `..._compact.csv`, `..._compact_disk_tensor.csv` | three smallest sizes per method, square and disk |
| Q-E6b | `e6b_placement_disk.csv` | n = 49, three weights, two clouds |
| Q-E6c | `e6c_offsets.log` | the whole script |
| Q-E7 | `e7_strong_galerkin_2d.csv` | two smallest n, m = 4, 6, G = 2, 3, 4, both systems |
| Q-E7b | `e7b_strong_galerkin_disk.csv` | n = 9, 13, 17, both variants |
| Q-E7c | `e7c_rule_and_galerkin.log` | n = 25, 33, all cases |
| Q-E7d | `e7d_single_c.csv` | n = 5 to 13, both methods |
| Q-E8 | `e8_compact_1d.csv` | n = 9 to 65, both problems, m = 4, 6, all methods |
| Q-E9 | `paper2/e9_rule_1d.csv` | n = 9 to 65, all variants |
| Q-E10 | `paper2/e10_osc_1d.csv` | n <= 65, OSC r = 3, 4, 5 and SWIMLS m = 4, 6 |
| Q-E11 | `paper2/e11_embedded_2d.csv` | n = 9, 17, all problems and methods |
| Q-E12 | `e12_tuned_fem.csv` | three smallest sizes of every sequence (SWIMLS, NGSolve h- and p-versions, scikit-fem) |
| Q-E13 | `e13_3d.csv` | two smallest n, cube and ball, both methods |
| Q-E16 | `e16_weak_bump_1d_work.csv`, `..._scan.csv` | n = 9, 17, 33, all methods; same supports and VCI rules chosen |
