"""Table: sensitivity to the placement of the collocation points on the disk (E6b, E6c), + PDE
m = 6.  Per weight: max nodal error on the h/2 and h/3 collocation clouds at n = 49 and 73 and their
spread (E6b), and the interior consistency error of the Laplacian row over 625 offsets of a point in
a cell (E6c: median, max, max/median).  Writes results/paper2/tab_placement.{tex,csv}."""
import re

from paper2.common import RES, load, sci, write_table

WEIGHTS = [("tensor bump $2.25h$ + rule", "tensor bump 2.25h + rule"),
           ("circular bump $2.0h$ + rule", "circular bump 2.0h + rule"),
           ("Gaussian, $c=0.875$", "Gaussian c=0.875")]
PAT = re.compile(r"^(.+?)\s+consistency error min ([0-9.e+-]+) median ([0-9.e+-]+) max ([0-9.e+-]+)")


def main():
    cons = {}
    for line in (RES / "e6c_offsets.log").read_text().splitlines():
        m = PAT.match(line)
        if m:
            cons[m[1].strip()] = tuple(float(m[i]) for i in (2, 3, 4))
    rows, raw = [], []
    for label, w in WEIGHTS:
        data = load("e6b_placement_disk.csv", weight=w)
        cells, vals = [label], [w]
        for n in (49, 73):
            e = {r["cloud"]: r["err"] for r in data if int(r["n"]) == n}
            sp = max(e.values()) / min(e.values())
            cells += [sci(e["h/2"]), sci(e["h/3"]), f"{sp:.1f}"]
            vals += [e["h/2"], e["h/3"], sp]
        mn, md, mx = cons[w]
        cells += [sci(md), sci(mx), f"{mx / md:.1f}"]
        vals += [md, mx, mx / md]
        rows.append(cells)
        raw.append(vals)
    head = ["weight", "$n=49$, $h/2$", "$h/3$", "spread", "$n=73$, $h/2$", "$h/3$", "spread",
            "consistency, median", "max", "max/median"]
    write_table("tab_placement", head, rows, raw,
                ["weight", "err_n49_h2", "err_n49_h3", "spread_n49", "err_n73_h2", "err_n73_h3",
                 "spread_n73", "consistency_median", "consistency_max", "consistency_max_over_median"],
                caption="Disk, +PDE m=6: error on two collocation clouds (E6b) and interior consistency error over point offsets (E6c)")


if __name__ == "__main__":
    main()
