"""Figure and table: 1-D error versus time, SWIMLS collocation against orthogonal spline collocation
OSC (C^1, degree r = 3, 4, 5, r - 1 Gauss points per interval) (E10).

Figures fig_osc_1d.pdf / fig_osc_1d_unknowns.pdf: err_L2 versus wall time / unknowns for robin and layer (eps = 1e-3); SWIMLS +ODE m = 4,
6 and SWIMLS {y, y'} m = 6 against OSC r = 3, 4, 5.  Table tab_osc_1d: every method, time /
unknowns / nonzeros per row / factor nonzeros to err_L2 = 1e-8 and 1e-10, best err_L2 and best
nodal error.  Data: results/paper2/e10_osc_1d.csv.
"""
import csv

from paper2.common import (OUT, best, save, fmt_big, fmt_int, fmt_time, load, reach, sci, series,
                           setup, write_table)

SRC = "paper2/e10_osc_1d.csv"
PROBLEMS = [("robin", "Robin problem"), ("layer eps=1e-3", r"boundary layer, $\varepsilon=10^{-3}$")]
FIG = [("swimls6", "SWIMLS $\\{y,y',y''\\}$, $m=6$", "SWIMLS +ODE m=6"),
       ("base3", "OSC $r=4$", "OSC r=4"),
       ("swimls4", "SWIMLS $\\{y,y',y''\\}$, $m=4$", "SWIMLS +ODE m=4"),
       ("base2", "OSC $r=3$", "OSC r=3"),
       ("gauss6", "SWIMLS $\\{y,y'\\}$, $m=6$", "SWIMLS y,y' m=6"),
       ("base5", "OSC $r=5$", "OSC r=5")]
TABLE = [("SWIMLS $\\{y,y',y''\\}$, $m=4$", "SWIMLS +ODE m=4"),
         ("SWIMLS $\\{y,y',y''\\}$, $m=6$", "SWIMLS +ODE m=6"),
         ("SWIMLS $\\{y,y'\\}$, $m=4$", "SWIMLS y,y' m=4"),
         ("SWIMLS $\\{y,y'\\}$, $m=6$", "SWIMLS y,y' m=6"),
         ("OSC $r=3$", "OSC r=3"), ("OSC $r=4$", "OSC r=4"), ("OSC $r=5$", "OSC r=5")]
TARGETS = (1e-8, 1e-10)


def main():
    plt = setup()
    with open(OUT / "fig_osc_1d.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["problem", "series", "method", "n", "unknowns", "t_total", "err_L2"])
        for pname, _ in PROBLEMS:
            for key, label, method in FIG:
                for r in sorted(load(SRC, problem=pname, method=method), key=lambda r: r["n"]):
                    w.writerow([pname, label, method, int(r["n"]), int(r["unknowns"]),
                                f"{r['t_total']:.6g}", f"{r['err_L2']:.6g}"])
    for xkey, xlabel, fname in (("t_total", "wall time (s)", "fig_osc_1d.pdf"),
                                ("unknowns", "unknowns", "fig_osc_1d_unknowns.pdf")):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
        for ax, (pname, ptitle) in zip(axes, PROBLEMS):
            for key, label, method in FIG:
                rows = sorted(load(SRC, problem=pname, method=method), key=lambda r: r[xkey])
                series(ax, [r[xkey] for r in rows], [r["err_L2"] for r in rows], key, label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title(ptitle, fontsize=8.5)
        axes[0].set_ylabel("$L^2$ error")
        fig.tight_layout(w_pad=1.2, rect=(0, 0.16, 1, 1))
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, handlelength=2.8, columnspacing=1.6,
                   bbox_to_anchor=(0.5, 0.0))
        save(fig, fname)
        plt.close(fig)

    rows, raw, groups = [], [], []
    for pname, ptitle in PROBLEMS:
        groups.append((len(rows), ptitle))
        for label, method in TABLE:
            data = load(SRC, problem=pname, method=method)
            cells, vals = [label], [pname, method]
            for t in TARGETS:
                tt, r = reach(data, "t_total", t, "err_L2")
                if r is None:
                    cells += ["--"] * 4
                    vals += [None] * 4
                    continue
                u = reach(data, "unknowns", t, "err_L2")[0]
                f = reach(data, "factor_nnz", t, "err_L2")[0]
                cells += [fmt_time(tt), fmt_int(u), f"{r['nnz_per_row']:.0f}", fmt_big(f)]
                vals += [tt, u, r["nnz_per_row"], f]
            bl, bn = best(data, "err_L2"), best(data, "err_nodes")
            cells += [sci(bl["err_L2"]), sci(bn["err_nodes"])]
            vals += [bl["err_L2"], bn["err_nodes"]]
            rows.append(cells)
            raw.append(vals)
    head = ["method"]
    csvh = ["problem", "method"]
    for t, e in zip(TARGETS, (-8, -10)):
        head += [f"$t_{{10^{{{e}}}}}$ (s)", "unknowns", "nnz/row", "factor"]
        csvh += [f"time_{t:g}", f"unknowns_{t:g}", f"nnz_per_row_{t:g}", f"factor_nnz_{t:g}"]
    head += ["best $L^2$", "best nodal"]
    write_table("tab_osc_1d", head, rows, raw, csvh + ["best_err_L2", "best_err_nodes"],
                caption="1-D: SWIMLS collocation (bump, the paper's support table) vs OSC r=3,4,5 (E10); targets in err_L2",
                groups=groups)


if __name__ == "__main__":
    main()
