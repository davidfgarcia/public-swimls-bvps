"""Figures: max nodal error versus wall time and versus unknowns, square and disk (E6).

Square: SWIMLS tensor bump + boundary rule (+PDE m = 6 at 2.25h, {u, grad u} m = 4 at 1.75h),
SWIMLS + PDE m = 6 with the Gaussian weight (c = 0.875), compact 9-point FD.
Disk: the same SWIMLS set (tensor bump + rule), isoparametric P2 and P3 FEM.
Data: results/e6_error_vs_work_2d_compact.csv (square SWIMLS, FD, FEM),
results/e6_error_vs_work_2d_compact_disk_tensor.csv (disk SWIMLS), results/e6_error_vs_work_2d.csv
(Gaussian).  Writes results/paper2/fig_error_vs_{time,unknowns}_2d.pdf and
fig_error_vs_work_2d.csv (the plotted points).
"""
import csv

from paper2.common import OUT, load, save, setup, series

SETS = {
    "square": [
        ("swimls6", "SWIMLS +PDE, $m=6$, bump + rule",
         "e6_error_vs_work_2d_compact.csv", "SWIMLS + PDE m=6, tensor bump 2.25h + rule"),
        ("swimls4", r"SWIMLS $\{u,\nabla u\}$, $m=4$, bump + rule",
         "e6_error_vs_work_2d_compact.csv", "SWIMLS {u, grad u} m=4, tensor bump 1.75h + rule"),
        ("gauss6", "SWIMLS +PDE, $m=6$, Gaussian", "e6_error_vs_work_2d.csv", "SWIMLS + PDE m=6"),
        ("base3", "compact 9-point FD", "e6_error_vs_work_2d_compact.csv", "compact 9-point FD"),
    ],
    "disk": [
        ("swimls6", "SWIMLS +PDE, $m=6$, bump + rule",
         "e6_error_vs_work_2d_compact_disk_tensor.csv", "SWIMLS + PDE m=6, tensor bump 2.25h + rule"),
        ("swimls4", r"SWIMLS $\{u,\nabla u\}$, $m=4$, bump + rule",
         "e6_error_vs_work_2d_compact_disk_tensor.csv",
         "SWIMLS {u, grad u} m=4, tensor bump 1.75h + rule"),
        ("gauss6", "SWIMLS +PDE, $m=6$, Gaussian", "e6_error_vs_work_2d.csv", "SWIMLS + PDE m=6"),
        ("base3", "isoparametric P3 FEM", "e6_error_vs_work_2d_compact.csv", "isoparametric P3 FEM"),
        ("base2", "isoparametric P2 FEM", "e6_error_vs_work_2d_compact.csv", "isoparametric P2 FEM"),
    ],
}
ORDER = ["swimls6", "base3", "swimls4", "base2", "gauss6"]       # legend in palette-slot order
LABEL_KEY = {label: key for sets in SETS.values() for key, label, _, _ in sets}


def data():
    out = {}
    for dom, sets in SETS.items():
        for key, label, path, method in sets:
            rows = sorted(load(path, domain=dom, method=method), key=lambda r: r["unknowns"])
            if not rows:
                raise SystemExit(f"no rows for {dom} / {method} in {path}")
            out[dom, key] = (label, path, method, rows)
    return out


def main():
    plt = setup()
    d = data()
    with open(OUT / "fig_error_vs_work_2d.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["domain", "series", "source", "method", "size", "unknowns", "t_total", "err"])
        for (dom, key), (label, path, method, rows) in d.items():
            for r in rows:
                w.writerow([dom, label, path, method, int(r["size"]), int(r["unknowns"]),
                            f"{r['t_total']:.6g}", f"{r['err']:.6g}"])
    for xkey, xlabel, fname in (("t_total", "wall time (s)", "fig_error_vs_time_2d.pdf"),
                                ("unknowns", "unknowns", "fig_error_vs_unknowns_2d.pdf")):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True)
        for ax, dom in zip(axes, ("square", "disk")):
            keys = sorted((k for (dd, k) in d if dd == dom), key=ORDER.index)
            for key in keys:
                label, _, _, rows = d[dom, key]
                rows = sorted(rows, key=lambda r: r[xkey])
                series(ax, [r[xkey] for r in rows], [r["err"] for r in rows], key, label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title("unit square" if dom == "square" else "unit disk", fontsize=8.5)
        axes[0].set_ylabel("max nodal error")
        axes[0].set_ylim(1e-14, 1e-1)
        hand = {}
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                hand.setdefault(lab, h)
        labs = sorted(hand, key=lambda lab: ORDER.index(LABEL_KEY[lab]))
        fig.tight_layout(w_pad=1.2, rect=(0, 0.17, 1, 1))
        fig.legend([hand[lab] for lab in labs], labs, loc="lower center", ncol=3,
                   handlelength=2.8, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        save(fig, fname)
        plt.close(fig)


if __name__ == "__main__":
    main()
