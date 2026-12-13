"""Table: strong-form Galerkin (G = 4, degree-7 background rule on the curved P3 mesh, one level
finer than h) on the disk against collocation (tensor bump 2.25h + rule) and P3 FEM, + PDE m = 6
(E7b, E6).  Writes results/paper2/tab_galerkin_disk.{tex,csv}."""
from paper2.common import load, work_cells, work_csv_header, work_header, write_table

TARGETS = (1e-8, 1e-10)
CASES = [
    ("strong form, single $3.0h$", "e7b_strong_galerkin_disk.csv",
     "Galerkin square, + PDE m=6 tensor, no rule 3.0h"),
    ("strong form, $2.25h$ + rule", "e7b_strong_galerkin_disk.csv",
     "Galerkin square, + PDE m=6 tensor, rule 2.25h"),
    ("collocation, $2.25h$ + rule", "e6_error_vs_work_2d_compact_disk_tensor.csv",
     "SWIMLS + PDE m=6, tensor bump 2.25h + rule"),
    ("isoparametric P3 FEM", "e6_error_vs_work_2d_compact.csv", "isoparametric P3 FEM"),
]


def main():
    rows, raw = [], []
    for label, path, method in CASES:
        tex, vals = work_cells(load(path, domain="disk", method=method), TARGETS)
        rows.append([label] + tex)
        raw.append([label, path, method] + vals)
    write_table("tab_galerkin_disk", ["method"] + work_header(TARGETS), rows, raw,
                ["method", "source", "source_method"] + work_csv_header(TARGETS),
                caption="Disk, +PDE m=6, tensor bump: strong-form Galerkin G=4 vs collocation and P3 (E7b, E6)")


if __name__ == "__main__":
    main()
