"""Table: embedded (+PDE) against Hermite {u, grad u} data on the square (E11), tensor bump + rule.
Per problem and m: max nodal error of both at n = 33 and 65, their ratio (Hermite / embedded, > 1
means the embedded data are better), the ratio at equal time (Hermite error interpolated log-log at
the time of the embedded run with n = 33), and the best errors.
Data: results/paper2/e11_embedded_2d.csv.  Writes results/paper2/tab_embedded_2d.{tex,csv}."""
import numpy as np

from paper2.common import best, load, sci, write_table

SRC = "paper2/e11_embedded_2d.csv"
PROBLEMS = [("smooth", "$\\Delta u=f$, Dirichlet"), ("robin", "$\\Delta u=f$, Robin"),
            ("layer eps=0.001", "$-\\varepsilon\\Delta u+u=f$, $\\varepsilon=10^{-3}$"),
            ("layer eps=0.0001", "$\\varepsilon=10^{-4}$"),
            ("layer eps=1e-05", "$\\varepsilon=10^{-5}$")]
EQ_N = (33, 65)
T_AT = 33


def at_time(rows, t):
    rows = sorted(rows, key=lambda r: r["t_total"])
    ts = np.log([r["t_total"] for r in rows])
    es = np.log([r["err"] for r in rows])
    if not ts[0] <= np.log(t) <= ts[-1]:
        return np.nan
    return float(np.exp(np.interp(np.log(t), ts, es)))


def main():
    rows, raw = [], []
    for pname, ptitle in PROBLEMS:
        for m in (4, 6):
            H = [r for r in load(SRC, problem=pname, mode="hermite") if int(r["m"]) == m]
            E = [r for r in load(SRC, problem=pname, mode="embedded") if int(r["m"]) == m]
            if not H or not E:
                continue
            cells, vals = [ptitle if m == 4 else "", f"${m}$"], [pname, m]
            for n in EQ_N:
                h = [r["err"] for r in H if int(r["n"]) == n][0]
                e = [r["err"] for r in E if int(r["n"]) == n][0]
                cells += [sci(h), sci(e), f"{h / e:.2g}"]
                vals += [h, e, h / e]
            e65 = [r for r in E if int(r["n"]) == T_AT][0]
            rt = at_time(H, e65["t_total"]) / e65["err"]
            cells += [f"{rt:.2g}" if np.isfinite(rt) else "--", sci(best(H)["err"]),
                      sci(best(E)["err"])]
            vals += [rt, best(H)["err"], best(E)["err"]]
            rows.append(cells)
            raw.append(vals)
    head = ["problem", "$m$"]
    csvh = ["problem", "m"]
    for n in EQ_N:
        head += [f"$n={n}$: Hermite", "embedded", "ratio"]
        csvh += [f"err_hermite_n{n}", f"err_embedded_n{n}", f"ratio_n{n}"]
    head += [f"ratio, equal time", "best Hermite", "best embedded"]
    csvh += [f"ratio_equal_time_at_embedded_n{T_AT}", "best_hermite", "best_embedded"]
    write_table("tab_embedded_2d", head, rows, raw, csvh,
                caption="Square, tensor bump + rule: Hermite {u, grad u} vs embedded (+PDE) data (E11); max nodal error",
                colspec="ll" + "r" * (len(head) - 2))


if __name__ == "__main__":
    main()
