"""Table: 1-D collocation with and without the boundary rule (E9).  Bump weight; an earlier single c
against the interior c with the per-point rule at the ends (and the rule on the single c as a
control).  err_L2 at n = 65 and 257, time and n to err_L2 = 1e-8 and 1e-10, nonzeros per row,
best err_L2, largest support factor used.  Data: results/paper2/e9_rule_1d.csv."""
from paper2.common import best, fmt_int, fmt_time, load, reach, sci, write_table

SRC = "paper2/e9_rule_1d.csv"
PROBLEMS = [("robin", "Robin"), ("layer eps=1e-3", "layer")]
MODES = [("embedded", "$\\{y,y',y''\\}$"), ("hermite", "$\\{y,y'\\}$")]
VARIANTS = [("single c", "single $c$"), ("rule, c_int", "rule, interior $c$"),
            ("rule, single c", "rule, single $c$")]
EQ_N = (65, 257)
TARGETS = (1e-8, 1e-10)


def main():
    rows, raw, groups = [], [], []
    for pname, ptitle in PROBLEMS:
        for m in (4, 6):
            for mode, mtitle in MODES:
                data_all = [r for r in load(SRC, problem=pname, mode=mode)
                            if int(r["m"]) == m and r.get("status", "ok") == "ok"]
                if not data_all:
                    continue
                groups.append((len(rows), f"{ptitle}, {mtitle}, $m={m}$"))
                for vkey, vlabel in VARIANTS:
                    data = [r for r in data_all if r["variant"] == vkey]
                    if not data:
                        continue
                    c = data[0]["c"]
                    cells, vals = [f"{vlabel}, $c={c:g}$"], [pname, m, mode, vkey, c]
                    for n in EQ_N:
                        r = [x for x in data if int(x["n"]) == n]
                        cells.append(sci(r[0]["err_L2"]) if r else "--")
                        vals.append(r[0]["err_L2"] if r else None)
                    for t in TARGETS:
                        tt, r = reach(data, "t_total", t, "err_L2")
                        nn = reach(data, "n", t, "err_L2")[0] if r is not None else None
                        cells += [fmt_time(tt) if r is not None else "--",
                                  fmt_int(nn) if r is not None else "--"]
                        vals += [tt if r is not None else None, nn]
                    b = best(data, "err_L2")
                    per = max(x["nnz_per_row"] for x in data)
                    grown = max(x["grown_max"] for x in data)
                    cells += [f"{per:.0f}", sci(b["err_L2"]), f"{grown:.2f}"]
                    vals += [per, b["err_L2"], grown]
                    rows.append(cells)
                    raw.append(vals)
    head = (["support"] + [f"$n={n}$" for n in EQ_N]
            + [x for t in (-8, -10) for x in (f"$t_{{10^{{{t}}}}}$ (s)", "$n$")]
            + ["nnz/row", "best $L^2$", "max $\\delta/\\delta_0$"])
    csvh = (["problem", "m", "mode", "variant", "c"] + [f"err_L2_n{n}" for n in EQ_N]
            + [x for t in TARGETS for x in (f"time_{t:g}", f"n_{t:g}")]
            + ["nnz_per_row_max", "best_err_L2", "support_factor_max"])
    write_table("tab_rule_1d", head, rows, raw, csvh,
                caption="1-D collocation, bump weight: single c vs the boundary rule (E9); err_L2",
                groups=groups)


if __name__ == "__main__":
    main()
