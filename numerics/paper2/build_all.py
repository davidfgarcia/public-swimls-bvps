"""Rebuild every figure and table from results/, and write results/paper2/MANIFEST.md.

    python3 -m paper2.build_all

Each entry: the script, its outputs in results/paper2/, what it is for in the paper, and the raw data
it reads.  Figures are vector PDF; tables are booktabs `tabular` fragments (\\input them inside a
table environment; needs \\usepackage{booktabs}) with a CSV of the unrounded values beside each.
"""
import importlib
import time

from paper2.common import OUT

ENTRIES = [
    ("fig_error_vs_work_2d", ["fig_error_vs_time_2d.pdf", "fig_error_vs_unknowns_2d.pdf",
                              "fig_error_vs_work_2d.csv"],
     "Figure: 2-D max nodal error versus wall time and versus unknowns, square and disk "
     "(SWIMLS tensor bump + rule m = 4, 6; Gaussian m = 6; 9-point FD; P2/P3 FEM)",
     "E6: e6_error_vs_work_2d_compact.csv, e6_error_vs_work_2d_compact_disk_tensor.csv, "
     "e6_error_vs_work_2d.csv"),
    ("tab_galerkin_square", ["tab_galerkin_square.tex", "tab_galerkin_square.csv"],
     "Table: strong-form Galerkin G = 4 vs collocation on the square, like for like (single 3.0h) "
     "and in the paper's setting (2.25h + rule)",
     "E7d: e7d_single_c.csv; E7: e7_strong_galerkin_2d.csv; E6: e6_error_vs_work_2d_compact.csv"),
    ("tab_galerkin_rule", ["tab_galerkin_rule.tex", "tab_galerkin_rule.csv"],
     "Table: the boundary rule and the strong form (errors at n = 25-65)",
     "E7c: e7c_rule_and_galerkin.log"),
    ("tab_galerkin_disk", ["tab_galerkin_disk.tex", "tab_galerkin_disk.csv"],
     "Table: strong-form Galerkin on the disk vs collocation and P3 FEM",
     "E7b: e7b_strong_galerkin_disk.csv; E6: e6_error_vs_work_2d_compact_disk_tensor.csv, "
     "e6_error_vs_work_2d_compact.csv"),
    ("tab_placement", ["tab_placement.tex", "tab_placement.csv"],
     "Table: placement sensitivity on the disk, tensor vs circular bump vs Gaussian",
     "E6b: e6b_placement_disk.csv; E6c: e6c_offsets.log"),
    ("tab_e12", ["tab_e12.tex"],
     "Table: tuned FEM (NGSolve) vs compiled SWIMLS on the disk, the runs bracketing 1e-10 (Q-E12)",
     "E12: results/e12_tuned_fem.csv"),
    ("tab_weak_bump_1d", ["tab_weak_bump_1d.tex", "tab_weak_bump_1d.csv"],
     "Table: 1-D weak-form Galerkin (Gauss, VCI) with the bump weight vs collocation (single support and rule): "
     "time to 1e-8 / 1e-10, nonzeros per row, equal-n error ratios (Q-E16)",
     "E16: results/e16_weak_bump_1d_work.csv"),
]
# Entries built only when their experiment's data and summary exist.
OPTIONAL = [
    ("tab_galerkin_1d", ["tab_galerkin_1d.tex", "tab_galerkin_1d.csv"],
     "Table: 1-D collocation vs strong-form Galerkin G = 4 with compact supports (the paper's 1-D "
     "support table)", "E8: results/e8_compact_1d.csv"),
    ("tab_rule_1d", ["tab_rule_1d.tex", "tab_rule_1d.csv"],
     "Table: 1-D collocation with and without the boundary rule", "E9: paper2/e9_rule_1d.csv"),
    ("fig_osc_1d", ["fig_osc_1d.pdf", "fig_osc_1d_unknowns.pdf", "fig_osc_1d.csv", "tab_osc_1d.tex", "tab_osc_1d.csv"],
     "Figures and table: 1-D error versus time and versus unknowns, SWIMLS collocation vs OSC r = 3, 4, 5",
     "E10: paper2/e10_osc_1d.csv"),
    ("tab_3d", ["tab_3d.tex", "tab_3d.csv"],
     "Table: 3-D convergence demo, Poisson on the cube and the ball (SWIMLS m = 4, 6)",
     "E13: results/e13_3d.csv"),
    ("tab_embedded_2d", ["tab_embedded_2d.tex", "tab_embedded_2d.csv"],
     "Table: embedded (+PDE) vs Hermite {u, grad u} in 2-D: smooth, Robin, boundary layer",
     "E11: paper2/e11_embedded_2d.csv"),
]

RAW = [
    ("e9_rule_1d.csv, e9_rule_1d.log", "E9 raw data"),
    ("e10_osc_1d.csv, e10_osc_1d.log", "E10 raw data"),
    ("e11_embedded_2d.csv, e11_embedded_2d.log", "E11 raw data"),
]


def main():
    built = []
    for name, outs, what, src in ENTRIES + OPTIONAL:
        try:
            mod = importlib.import_module(f"paper2.{name}")
        except ModuleNotFoundError as exc:
            if (name, outs, what, src) in OPTIONAL and exc.name == f"paper2.{name}":
                continue
            raise
        if (name, outs, what, src) in OPTIONAL:
            data = (OUT / src.split("paper2/")[1] if "paper2/" in src
                    else OUT.parent / src.split("results/")[1])
            log = data.with_suffix(".log")
            # the experiments print their summary ("== ...") only once every run is done
            if not data.exists() or not log.exists() or "\n==" not in log.read_text():
                print(f"skipped {name} (its experiment has not finished)")
                continue
        t0 = time.perf_counter()
        mod.main()
        missing = [o for o in outs if not (OUT / o).exists()]
        if missing:
            raise SystemExit(f"{name} did not write {missing}")
        built.append((name, outs, what, src))
        print(f"built {name} ({time.perf_counter() - t0:.1f} s)")
    lines = ["# The paper: figures and tables",
             "",
             "Rebuild everything with `python3 -m paper2.build_all` from the repo root (reads",
             "`results/`, writes here; seconds). One script per figure or table in `paper2/`.",
             "Figures are vector PDF; tables are booktabs `tabular` fragments (`\\input` inside a",
             "`table` environment, `\\usepackage{booktabs}`), each with a CSV of the unrounded values.",
             "Times are wall times on the machine that ran them (see the experiment scripts for the setup).",
             "",
             "| file | paper use | script | data |",
             "|---|---|---|---|"]
    for name, outs, what, src in built:
        lines.append(f"| {', '.join(f'`{o}`' for o in outs)} | {what} | `paper2/{name}.py` | {src} |")
    raw = [(f, w) for f, w in RAW if all((OUT / x.strip()).exists() for x in f.split(","))]
    if raw:
        lines += ["", "Raw data (also here):", ""]
        lines += [f"- {', '.join(f'`{x.strip()}`' for x in f.split(','))}: {w}" for f, w in raw]
    (OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / "MANIFEST.md")


if __name__ == "__main__":
    main()
