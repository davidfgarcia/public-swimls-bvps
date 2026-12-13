"""Table: the Q-E12 runs that bracket the target error 1e-10 (tuned FEM against compiled SWIMLS on the disk).

For each method and each error measure (nodal; the common 20 000-point set, `err_fixed`): the last run above
1e-10 and the first run at or below it; the time to 1e-10 is the log-log interpolation of (error, time)
between them.  Unknowns: total / after static condensation (globally coupled), from the run at or below the
target.  Reads results/e12_tuned_fem.csv; writes results/paper2/tab_e12.tex.
(Same output as the paper's own table script; ported to the standard library.)
"""
import csv
import math

from paper2.common import OUT, RES

T = 1e-10
ROWS = [("SWIMLS $m{=}6$ + PDE", "SWIMLS + PDE m=6"), ("P3 (NGSolve)", "NGSolve P3"),
        ("P4", "NGSolve P4"), ("P5", "NGSolve P5"), ("P6", "NGSolve P6"), ("P7", "NGSolve P7"),
        ("P8", "NGSolve P8"), ("$p$-version, maxh 0.5", "NGSolve p-version, maxh 0.5"),
        ("P3 (skfem)", "isoparametric P3 FEM (skfem")]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def bracket(rows, col):
    s = sorted(rows, key=lambda r: r["size"])
    below = [r for r in s if r[col] <= T]
    if not below:
        return None
    b = below[0]
    above = [r for r in s if r[col] > T and r["size"] < b["size"]]
    if not above:
        return b, None, b["t_total"]
    a = above[-1]
    w = (math.log(T) - math.log(a[col])) / (math.log(b[col]) - math.log(a[col]))
    t = math.exp(math.log(a["t_total"]) + w * (math.log(b["t_total"]) - math.log(a["t_total"])))
    return b, a, t


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def thin(n):
    return f"{int(n):,}".replace(",", "\\,")


def main():
    data = []
    for r in csv.DictReader(open(RES / "e12_tuned_fem.csv")):
        data.append({k: (v if k == "method" else _num(v)) for k, v in r.items()})
    out = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
           r" & \multicolumn{4}{c}{run above $10^{-10}$} & \multicolumn{4}{c}{run at or below $10^{-10}$} \\",
           r"method & unknowns & $e_{\rm fix}$ & $t$ (s) & & unknowns (cond.) & $e_{\rm fix}$ & $t$ (s) & $t_{10^{-10}}$ nodal / fixed (s)\\",
           r"\hline"]
    for label, key in ROWS:
        s = [r for r in data if r["method"].startswith(key)]
        rn, rf = bracket(s, "err_nodes"), bracket(s, "err_fixed")
        if rf is None:
            continue
        b, a, tf = rf
        tn = rn[2] if rn else float("nan")
        ua = "--" if a is None else thin(a["unknowns"])
        ea = "--" if a is None else sci(a["err_fixed"])
        ta = "--" if a is None else f"{a['t_total']:.3g}"
        ub = thin(b["unknowns"]) + (f" ({thin(b['unknowns_global'])})" if b["unknowns_global"] != b["unknowns"] else "")
        out.append(f"{label} & {ua} & {ea} & {ta} & & {ub} & {sci(b['err_fixed'])} & {b['t_total']:.3g} & "
                   f"{tn:.3g} / {tf:.3g} \\\\")
    out += [r"\hline", r"\end{tabular}"]
    (OUT / "tab_e12.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
