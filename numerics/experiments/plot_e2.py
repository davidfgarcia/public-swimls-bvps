"""Figure for E2: L2 error vs wall time and vs shape-function evaluations.

Run from the repo root after e2:  python3 -m experiments.plot_e2
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e2dc"
STYLE = {  # method -> (colour, linestyle, marker, legend label)
    "col y,y'": (INK, (0, (1, 1.5)), "s", "collocation, SWIMLS y, y′"),
    "col +ODE": ("#1baf7a", "-", "D", "collocation, SWIMLS + ODE"),
    "weak G*": ("#104281", "-", "o", "weak Galerkin, smallest converged G"),
    "weak G=8": ("#86b6ef", "-", "o", "weak Galerkin, G = 8"),
    "strong G=4": ("#eb6834", "--", "^", "strong Galerkin, G = 4"),
}
PANELS = [("robin", 4), ("robin", 6), ("layer eps=1e-3", 4), ("layer eps=1e-3", 6)]
NAMES = {"robin": "Smooth Robin problem", "layer eps=1e-3": "Boundary layers, ε = 10⁻³"}


def main():
    rows = list(csv.DictReader(open(ROOT / "results" / "e2_error_vs_work.csv")))
    for xkey, xlabel, fname in (("seconds", "wall time per solve (s)", "e2_error_vs_time"),
                                ("evals", "shape-function evaluations", "e2_error_vs_evals")):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
        for ax, (prob, m) in zip(axes.ravel(), PANELS):
            for method, (c, ls, mk, label) in STYLE.items():
                sel = sorted((r for r in rows if r["problem"] == prob and int(r["m"]) == m
                              and r["method"] == method), key=lambda r: int(r["n"]))
                ax.loglog([float(r[xkey]) for r in sel],
                          np.maximum([float(r["err_L2"]) for r in sel], 1e-16),
                          color=c, ls=ls, marker=mk, ms=6, lw=2, label=label)
            ax.set_title(f"{NAMES[prob]}, m = {m}", color=INK, fontsize=10.5, loc="left")
            ax.set_xlabel(xlabel, color=INK2)
            ax.set_ylabel("L² error", color=INK2)
            ax.grid(True, which="major", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=9)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                   labelcolor=INK)
        fig.suptitle("Error versus work (lower left is better)", color=INK, fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        out = ROOT / "figures" / fname
        fig.savefig(out.with_suffix(".png"), dpi=160)
        fig.savefig(out.with_suffix(".pdf"))
        print("wrote", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
