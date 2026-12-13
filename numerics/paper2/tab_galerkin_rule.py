"""Table: the boundary rule and the strong form (E7c).  Square, + PDE m = 6, tensor bump, square
systems; max nodal error and nonzeros per row at n = 25, 33, 49, 65.  Source: the E7c log
(results/e7c_rule_and_galerkin.log, errors only).  Writes results/paper2/tab_galerkin_rule.{tex,csv}."""
import re

from paper2.common import RES, sci, write_table

COLS = ["strong G=4, rule 2.25h", "strong G=4, no rule 3.0h", "strong G=2, no rule 3.0h",
        "collocation, no rule 3.0h", "collocation, rule 2.25h"]
HEAD = ["$n$", "strong $G=4$, rule $2.25h$", "strong $G=4$, single $3.0h$",
        "strong $G=2$, single $3.0h$", "collocation, single $3.0h$", "collocation, rule $2.25h$"]
PAT = re.compile(r"n=\s*(\d+) (.+?)\s+err ([0-9.e+-]+)\s+nnz/row (\d+)")


def main():
    data = {}
    for line in (RES / "e7c_rule_and_galerkin.log").read_text().splitlines():
        m = PAT.match(line)
        if m:
            data[int(m[1]), m[2].strip()] = (float(m[3]), int(m[4]))
    ns = sorted({n for n, _ in data})
    rows, raw = [], []
    for n in ns:
        cells = [str(n)]
        for c in COLS:
            e, k = data[n, c]
            cells.append(f"{sci(e)} ({k})")
            raw.append([n, c, e, k])
        rows.append(cells)
    write_table("tab_galerkin_rule", HEAD, rows, raw, ["n", "method", "err", "nnz_per_row"],
                caption="Square, +PDE m=6: max nodal error (nnz per row) with and without the boundary rule (E7c)")


if __name__ == "__main__":
    main()
