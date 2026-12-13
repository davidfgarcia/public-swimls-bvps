"""Table: strong-form Galerkin (G = 4) against collocation on the square, + PDE m = 6, tensor bump
(E7d like for like with a single 3.0h support; E7 and E6 with the paper's setting 2.25h + rule).
Time, unknowns, nonzeros per row and factor nonzeros to max nodal error 1e-8 and 1e-10, best error.
Writes results/paper2/tab_galerkin_square.{tex,csv}."""
from paper2.common import load, work_cells, work_csv_header, work_header, write_table

TARGETS = (1e-8, 1e-10)
CASES = [
    ("single support $3.0h$", [
        ("strong form, $G=4$", "e7d_single_c.csv", "strong G=4, single 3.0h"),
        ("collocation", "e7d_single_c.csv", "collocation, single 3.0h")]),
    ("$2.25h$ + boundary rule (the paper's setting)", [
        ("strong form, $G=4$", "e7_strong_galerkin_2d.csv", "Galerkin square G=4, + PDE m=6"),
        ("collocation", "e6_error_vs_work_2d_compact.csv",
         "SWIMLS + PDE m=6, tensor bump 2.25h + rule")]),
]


def main():
    rows, raw, groups = [], [], []
    for glabel, cases in CASES:
        groups.append((len(rows), glabel))
        for label, path, method in cases:
            data = load(path, domain="square", method=method)
            tex, vals = work_cells(data, TARGETS)
            rows.append([label] + tex)
            raw.append([glabel, label, path, method] + vals)
    write_table("tab_galerkin_square", ["method"] + work_header(TARGETS), rows, raw,
                ["support", "method", "source", "source_method"] + work_csv_header(TARGETS),
                caption="Square, +PDE m=6, tensor bump: strong-form Galerkin G=4 vs collocation (E7d, E7, E6)",
                groups=groups)


if __name__ == "__main__":
    main()
