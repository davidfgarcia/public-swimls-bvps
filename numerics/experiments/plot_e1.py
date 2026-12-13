"""Figure for E1: L2 error vs n, collocation vs weak / strong Galerkin at several G.

Run from the repo root after e1:  python3 -m experiments.plot_e1 [csv]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e2dc"
BLUE = {2: "#9ec5f4", 4: "#5598e7", 8: "#2a78d6", 16: "#104281"}   # one-hue ramp: G
ORANGE = "#eb6834"
PANELS = [("cubic", 4, "(a) Patch test: cubic exact solution, m = 4"),
          ("robin", 4, "(b) Smooth Robin problem, m = 4"),
          ("robin", 6, "(c) Smooth Robin problem, m = 6"),
          ("layer eps=1e-3", 6, "(d) Boundary layers, ε = 10⁻³, m = 6")]


def main(path=None):
    rows = list(csv.DictReader(open(path or ROOT / "results" / "e1_galerkin_quadrature.csv")))

    def series(prob, m, method, G, cells="aligned"):
        sel = [r for r in rows if r["problem"] == prob and int(r["m"]) == m
               and r["method"] == method and int(r["G"]) == G and r["cells"] == cells]
        sel.sort(key=lambda r: int(r["n"]))
        return (np.array([int(r["n"]) for r in sel]),
                np.maximum([float(r["err_L2"]) for r in sel], 1e-16))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), sharex=True)
    for ax, (prob, m, title) in zip(axes.ravel(), PANELS):
        n, e = series(prob, m, "col", 2)
        ax.loglog(n, e, color=INK, ls=(0, (1, 1.5)), marker="s", ms=6, lw=2,
                  label="collocation (= strong, G = 2)")
        for G, c in BLUE.items():
            n, e = series(prob, m, "weak", G)
            ax.loglog(n, e, color=c, marker="o", ms=6, lw=2, label=f"weak Galerkin, G = {G}")
        n, e = series(prob, m, "strong", 4)
        ax.loglog(n, e, color=ORANGE, ls="--", marker="D", ms=6, lw=2,
                  label="strong Galerkin, G = 4")
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("number of nodes n", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("L² error", color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.suptitle("Same SWIMLS trial space and unknowns; only the discrete equations differ "
                 "(G = Gauss points per node interval)", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = ROOT / "figures" / "e1_galerkin_quadrature"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main(*sys.argv[1:2])
