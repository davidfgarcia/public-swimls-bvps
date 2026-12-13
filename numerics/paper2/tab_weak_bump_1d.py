"""Table: 1-D weak-form Galerkin with the bump weight against SWIMLS collocation (E16).
Per problem and m: time to err_L2 = 1e-8 and 1e-10 of embedded collocation (single support, paper c), of the
best collocation (single or rule, either trial space), and of the best Galerkin at c_weak (weak G*, weak G=96,
VCI G=4, 8, either trial space), the ratio, nonzeros per row, and the equal-n accuracy ratio (n = 9..129) of
VCI G=4 Hermite and of exactly integrated Galerkin against embedded collocation.
Reads results/e16_weak_bump_1d_work.csv; writes results/paper2/tab_weak_bump_1d.{tex,csv}."""
import collections
import csv
from pathlib import Path

import numpy as np

from paper2.common import reach

ROOT = Path(__file__).resolve().parents[1]


def main():
    R = list(csv.DictReader(open(ROOT / "results" / "e16_weak_bump_1d_work.csv")))
    D = collections.defaultdict(list)
    for r in R:
        for k in ("err_L2", "t_total", "n", "nnz_per_row", "G"):
            r[k] = float(r[k])
        r["err"] = r["err_L2"]
        D[r["problem"], int(r["m"]), r["mode"], r["method"]].append(r)
    # weak G*: smallest G within 10 % of G = 96 at each n
    for key in [k for k in D if k[3] == "weak G=96"]:
        ref = {int(r["n"]): r["err_L2"] for r in D[key]}
        star = []
        for n in sorted(ref):
            cand = sorted((r for (p, m, mo, me), rows in D.items() if (p, m, mo) == key[:3] and me.startswith("weak G=")
                           for r in rows if int(r["n"]) == n), key=lambda r: r["G"])
            ok = [r for r in cand if r["err_L2"] <= 1.1 * ref[n]]
            if ok and n <= 513:
                star.append(ok[0])
        D[key[:3] + ("weak G*",)] = star
    GAL = ("weak G*", "weak G=96", "vci G=4", "vci G=8")
    COL = ("col single", "col rule")


    def best(p, m, methods, target):
        out = (np.inf, None, None)
        for mode in ("hermite", "embedded"):
            for me in methods:
                t, r = reach(D[p, m, mode, me], "t_total", target)
                if r is not None and t < out[0]:
                    out = (t, f"{me} ({mode[:3]})", r)
        return out


    rows = []
    for p in ("robin", "layer eps=1e-3"):
        for m in (4, 6):
            ref = {int(r["n"]): r["err_L2"] for r in D[p, m, "embedded", "col single"]}
            eq = {}
            for lab, mode, me in (("vci4_herm", "hermite", "vci G=4"), ("exact_herm", "hermite", "weak G=96"),
                                  ("exact_emb", "embedded", "weak G=96")):
                v = {int(r["n"]): r["err_L2"] for r in D[p, m, mode, me]}
                rr = [v[n] / ref[n] for n in (9, 17, 33, 65, 129) if n in v and n in ref]
                eq[lab] = (min(rr), max(rr))
            for target in (1e-8, 1e-10):
                te, re = reach(D[p, m, "embedded", "col single"], "t_total", target)
                tc, lc, rc = best(p, m, COL, target)
                tg, lg, rg = best(p, m, GAL, target)
                rows.append(dict(problem=p, m=m, target=target, t_col_emb_single=te,
                                 nnz_col_emb_single=re["nnz_per_row"] if re else np.nan, t_col_best=tc, col_best=lc,
                                 nnz_col=rc["nnz_per_row"] if rc else np.nan, t_gal_best=tg, gal_best=lg,
                                 nnz_gal=rg["nnz_per_row"] if rg else np.nan, ratio_gal_over_col_emb=tg / te,
                                 ratio_gal_over_col_best=tg / tc,
                                 **{f"eqn_{k}_{s}": v[i] for k, v in eq.items() for i, s in enumerate(("min", "max"))}))
    out = ROOT / "results" / "paper2"
    with open(out / "tab_weak_bump_1d.csv", "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    name = {"robin": "smooth (Robin)", "layer eps=1e-3": r"layer $\varepsilon = 10^{-3}$"}
    lines = [r"\begin{tabular}{llrrrlrrrrrrl}", r"\toprule",
             r"problem & $m$ & target & \multicolumn{2}{c}{collocation, embedded, single} & "
             r"\multicolumn{3}{c}{best collocation} & \multicolumn{2}{c}{best Galerkin} & "
             r"\multicolumn{2}{c}{ratio G/C} & equal $n$: VCI\,$G{=}4$ / exact \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
             r" & & & time [s] & nnz/row & variant & time [s] & nnz/row & time [s] & nnz/row & emb.\ single & best & "
             r"error ratio \\", r"\midrule"]
    for r in rows:
        lines.append(f"{name[r['problem']]} & {r['m']} & $10^{{{int(np.log10(r['target']))}}}$ & "
                     f"{r['t_col_emb_single']:.3f} & {r['nnz_col_emb_single']:.1f} & "
                     f"{r['col_best'].removeprefix('col ')} & {r['t_col_best']:.3f} & {r['nnz_col']:.1f} & "
                     f"{r['t_gal_best']:.3f} & {r['nnz_gal']:.1f} & {r['ratio_gal_over_col_emb']:.2f} & "
                     f"{r['ratio_gal_over_col_best']:.2f} & "
                     f"{r['eqn_vci4_herm_min']:.2g}--{r['eqn_vci4_herm_max']:.2g} / "
                     f"{min(r['eqn_exact_herm_min'], r['eqn_exact_emb_min']):.2g}--{max(r['eqn_exact_herm_max'], r['eqn_exact_emb_max']):.2g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_weak_bump_1d.tex").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"{r['problem'][:5]} m={r['m']} {r['target']:g}: col emb single {r['t_col_emb_single']:.3g} | best col "
              f"{r['t_col_best']:.3g} {r['col_best']} nnz {r['nnz_col']:.1f} | best Gal {r['t_gal_best']:.3g} {r['gal_best']} "
              f"nnz {r['nnz_gal']:.1f} | G/Cemb {r['ratio_gal_over_col_emb']:.2f} G/Cbest {r['ratio_gal_over_col_best']:.2f} | "
              f"eq-n vci4herm {r['eqn_vci4_herm_min']:.2g}-{r['eqn_vci4_herm_max']:.2g} exact h {r['eqn_exact_herm_min']:.2g}-"
              f"{r['eqn_exact_herm_max']:.2g} e {r['eqn_exact_emb_min']:.2g}-{r['eqn_exact_emb_max']:.2g}")


if __name__ == "__main__":
    main()
