# The paper: figures and tables

Rebuild everything with `python3 -m paper2.build_all` from the repo root (reads
`results/`, writes here; seconds). One script per figure or table in `paper2/`.
Figures are vector PDF; tables are booktabs `tabular` fragments (`\input` inside a
`table` environment, `\usepackage{booktabs}`), each with a CSV of the unrounded values.
Times are wall times on the machine that ran them (see the experiment scripts for the setup).

| file | paper use | script | data |
|---|---|---|---|
| `fig_error_vs_time_2d.pdf`, `fig_error_vs_unknowns_2d.pdf`, `fig_error_vs_work_2d.csv` | Figure: 2-D max nodal error versus wall time and versus unknowns, square and disk (SWIMLS tensor bump + rule m = 4, 6; Gaussian m = 6; 9-point FD; P2/P3 FEM) | `paper2/fig_error_vs_work_2d.py` | E6: e6_error_vs_work_2d_compact.csv, e6_error_vs_work_2d_compact_disk_tensor.csv, e6_error_vs_work_2d.csv |
| `tab_galerkin_square.tex`, `tab_galerkin_square.csv` | Table: strong-form Galerkin G = 4 vs collocation on the square, like for like (single 3.0h) and in the paper's setting (2.25h + rule) | `paper2/tab_galerkin_square.py` | E7d: e7d_single_c.csv; E7: e7_strong_galerkin_2d.csv; E6: e6_error_vs_work_2d_compact.csv |
| `tab_galerkin_rule.tex`, `tab_galerkin_rule.csv` | Table: the boundary rule and the strong form (errors at n = 25-65) | `paper2/tab_galerkin_rule.py` | E7c: e7c_rule_and_galerkin.log |
| `tab_galerkin_disk.tex`, `tab_galerkin_disk.csv` | Table: strong-form Galerkin on the disk vs collocation and P3 FEM | `paper2/tab_galerkin_disk.py` | E7b: e7b_strong_galerkin_disk.csv; E6: e6_error_vs_work_2d_compact_disk_tensor.csv, e6_error_vs_work_2d_compact.csv |
| `tab_placement.tex`, `tab_placement.csv` | Table: placement sensitivity on the disk, tensor vs circular bump vs Gaussian | `paper2/tab_placement.py` | E6b: e6b_placement_disk.csv; E6c: e6c_offsets.log |
| `tab_e12.tex` | Table: tuned FEM (NGSolve) vs compiled SWIMLS on the disk, the runs bracketing 1e-10 (Q-E12) | `paper2/tab_e12.py` | E12: results/e12_tuned_fem.csv |
| `tab_weak_bump_1d.tex`, `tab_weak_bump_1d.csv` | Table: 1-D weak-form Galerkin (Gauss, VCI) with the bump weight vs collocation (single support and rule): time to 1e-8 / 1e-10, nonzeros per row, equal-n error ratios (Q-E16) | `paper2/tab_weak_bump_1d.py` | E16: results/e16_weak_bump_1d_work.csv |
| `tab_galerkin_1d.tex`, `tab_galerkin_1d.csv` | Table: 1-D collocation vs strong-form Galerkin G = 4 with compact supports (the paper's 1-D support table) | `paper2/tab_galerkin_1d.py` | E8: results/e8_compact_1d.csv |
| `tab_rule_1d.tex`, `tab_rule_1d.csv` | Table: 1-D collocation with and without the boundary rule | `paper2/tab_rule_1d.py` | E9: paper2/e9_rule_1d.csv |
| `fig_osc_1d.pdf`, `fig_osc_1d_unknowns.pdf`, `fig_osc_1d.csv`, `tab_osc_1d.tex`, `tab_osc_1d.csv` | Figures and table: 1-D error versus time and versus unknowns, SWIMLS collocation vs OSC r = 3, 4, 5 | `paper2/fig_osc_1d.py` | E10: paper2/e10_osc_1d.csv |
| `tab_3d.tex`, `tab_3d.csv` | Table: 3-D convergence demo, Poisson on the cube and the ball (SWIMLS m = 4, 6) | `paper2/tab_3d.py` | E13: results/e13_3d.csv |
| `tab_embedded_2d.tex`, `tab_embedded_2d.csv` | Table: embedded (+PDE) vs Hermite {u, grad u} in 2-D: smooth, Robin, boundary layer | `paper2/tab_embedded_2d.py` | E11: paper2/e11_embedded_2d.csv |

Raw data (also here):

- `e9_rule_1d.csv`, `e9_rule_1d.log`: E9 raw data
- `e10_osc_1d.csv`, `e10_osc_1d.log`: E10 raw data
- `e11_embedded_2d.csv`, `e11_embedded_2d.log`: E11 raw data
