"""Table: 1-D collocation against the strong-form Galerkin at G = 4 with compact supports (E8).
Bump weight, the paper's 1-D support table; time / n / nonzeros per row to err_L2 = 1e-8 and 1e-10,
and the best err_L2.  Writes results/paper2/tab_galerkin_1d.{tex,csv}."""
from paper2.common import best, fmt_int, fmt_time, load, reach, sci, write_table

TARGETS = (1e-8, 1e-10)
METHODS = [("collocation, $\\{y,y',y''\\}$", "col +ODE"), ("collocation, $\\{y,y'\\}$", "col y,y'"),
           ("strong $G=4$, $\\{y,y',y''\\}$", "strong G=4 +ODE"),
           ("strong $G=4$, $\\{y,y'\\}$", "strong G=4 y,y'")]
PROBLEMS = [("robin", "Robin problem"), ("layer eps=1e-3", "boundary layer, $\\varepsilon=10^{-3}$")]


def main():
    rows, raw, groups = [], [], []
    for pname, ptitle in PROBLEMS:
        for m in (4, 6):
            groups.append((len(rows), f"{ptitle}, $m={m}$"))
            for label, method in METHODS:
                data = load("e8_compact_1d.csv", problem=pname, method=method)
                data = [r for r in data if int(r["m"]) == m]
                cells, vals = [label], [pname, m, method]
                for t in TARGETS:
                    tt, r = reach(data, "t_total", t, "err_L2")
                    if r is None:
                        cells += ["--", "--", "--"]
                        vals += [None] * 3
                        continue
                    n = reach(data, "n", t, "err_L2")[0]
                    cells += [fmt_time(tt), fmt_int(n), f"{r['nnz_per_row']:.0f}"]
                    vals += [tt, n, r["nnz_per_row"]]
                b = best(data, "err_L2")
                cells += [sci(b["err_L2"])]
                vals += [b["err_L2"]]
                rows.append(cells)
                raw.append(vals)
    head = ["method"]
    for t in TARGETS:
        e = int(round(__import__("math").log10(t)))
        head += [f"$t_{{10^{{{e}}}}}$ (s)", "$n$", "nnz/row"]
    head += ["best $L^2$ error"]
    csvh = ["problem", "m", "method"]
    for t in TARGETS:
        csvh += [f"time_{t:g}", f"n_{t:g}", f"nnz_per_row_{t:g}"]
    write_table("tab_galerkin_1d", head, rows, raw, csvh + ["best_err_L2"],
                caption="1-D, bump weight: collocation vs strong-form Galerkin G=4 (E8); targets in err_L2",
                groups=groups)


if __name__ == "__main__":
    main()
