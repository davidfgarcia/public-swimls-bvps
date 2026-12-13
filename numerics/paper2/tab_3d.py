"""Table: 3-D convergence demo (E13): SWIMLS collocation for Delta u = f on the unit cube and the
unit ball, Hermite {u, grad u} m = 4 and embedded {u, grad u, Delta u} m = 6, tensor bump + rule.
Per run: h, unknowns, nonzeros per row, factor nonzeros, max nodal error and its observed order,
max error on a fixed set of 1000 points, time (indicative: Python assembly) and peak memory.
Data: results/e13_3d.csv.  Writes results/paper2/tab_3d.{tex,csv}."""
import numpy as np

from paper2.common import fmt_big, fmt_int, fmt_time, load, sci, write_table

SRC = "e13_3d.csv"
DOMAINS = [("cube", "unit cube"), ("ball", "unit ball")]
METHODS = [("Hermite {u, grad u} m=4", "Hermite $\\{u,\\nabla u\\}$, $m=4$"),
           ("embedded {u, grad u, lap u} m=6", "embedded $\\{u,\\nabla u,\\Delta u\\}$, $m=6$")]


def main():
    rows, raw, groups = [], [], []
    for dom, dtitle in DOMAINS:
        for method, mtitle in METHODS:
            data = sorted(load(SRC, domain=dom, method=method), key=lambda r: r["n"])
            if not data:
                continue
            groups.append((len(rows), f"{dtitle}, {mtitle}"))
            prev = None
            for r in data:
                order = (np.log(prev["err_nodes"] / r["err_nodes"]) / np.log(prev["h"] / r["h"])
                         if prev else np.nan)
                cells = [f"{r['h']:.3g}", fmt_int(r["unknowns"]), f"{r['nnz'] / r['rows']:.0f}",
                         fmt_big(r["factor_nnz"]), sci(r["err_nodes"]),
                         f"{order:.1f}" if np.isfinite(order) else "--", sci(r["err_points"]),
                         fmt_time(r["t_total"]), f"{r['peak_GB']:.2g}"]
                rows.append(cells)
                raw.append([dom, method, int(r["n"]), r["h"], int(r["unknowns"]),
                            r["nnz"] / r["rows"], r["factor_nnz"], r["err_nodes"],
                            order, r["err_points"], r["t_total"], r["peak_GB"]])
                prev = r
    head = ["$h$", "unknowns", "nnz/row", "factor", "nodal error", "order", "error at points",
            "time (s)", "memory (GB)"]
    write_table("tab_3d", head, rows, raw,
                ["domain", "method", "n", "h", "unknowns", "nnz_per_row", "factor_nnz",
                 "err_nodes", "order_nodes", "err_points", "time_s", "peak_GB"],
                caption="3-D: SWIMLS collocation for Poisson on the cube and the ball (E13); times indicative",
                groups=groups)


if __name__ == "__main__":
    main()
