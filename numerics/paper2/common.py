"""Shared helpers for the paper's figure and table scripts (read results/, write results/paper2/)."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "paper2"
OUT.mkdir(parents=True, exist_ok=True)

TEXT = ("domain", "method", "problem", "mode", "variant", "weight", "cloud", "status")


def load(path, **match):
    """Rows of a results CSV as dicts (numbers as float), filtered by exact column matches."""
    out = []
    for r in csv.DictReader(open(RES / path)):
        if all(r.get(k) == v for k, v in match.items()):
            out.append({k: (v if k in TEXT else float(v)) for k, v in r.items() if v != ""})
    return out


def reach(rows, key, target, err="err", size=None):
    """`key` at which `err` first reaches `target`, and the first run that reaches it; (nan, None) if never.

    The runs are ordered once by problem size (`size`: "n" if the runs have it, else "unknowns"), never by
    `key`, so that every column taken at a target (time, unknowns, factor, nnz/row) comes from the same
    bracketing pair of runs: the first pair (a, b) in size order with err(a) > target >= err(b).  Within
    the pair, `key` is interpolated log-log in the error, with the same weight for every column."""
    if not rows:
        return np.nan, None
    size = size or ("n" if "n" in rows[0] else "unknowns")
    rows = sorted(rows, key=lambda r: r[size])
    if rows[0][err] <= target:
        return rows[0][key], rows[0]
    for a, b in zip(rows, rows[1:]):
        if a[err] > target >= b[err]:
            s = np.log(target / a[err]) / np.log(b[err] / a[err])
            return float(np.exp(np.log(a[key]) + s * np.log(b[key] / a[key]))), b
    return np.nan, None


def best(rows, err="err"):
    return min(rows, key=lambda r: r[err])


# --- figures ----------------------------------------------------------------------------------
# One fixed colour per method family, in the validated categorical order (dataviz default
# palette, light mode: slots 1-5 pass the lightness, chroma, CVD and normal-vision checks).
# Every series also has its own marker and line style, so identity never rests on colour alone
# (print, greyscale, colour-vision deficiency).
STYLE = {
    "swimls6": dict(color="#2a78d6", marker="o", ls="-"),     # slot 1 blue: the paper's method
    "base3": dict(color="#eb6834", marker="s", ls="--"),      # slot 2 orange: FD / P3 / OSC r=4
    "swimls4": dict(color="#1baf7a", marker="^", ls="-"),     # slot 3 aqua
    "base2": dict(color="#eda100", marker="D", ls=":"),       # slot 4 yellow: P2 / OSC r=3
    "gauss6": dict(color="#e87ba4", marker="v", ls="-."),     # slot 5 magenta
    "base5": dict(color="#008300", marker="P", ls="--"),      # slot 6 green: OSC r=5
}
INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.size": 8.5,
        "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.4,
        "lines.markersize": 4.5, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def save(fig, name):
    """Vector PDF without a creation date, so rebuilding unchanged data gives identical files."""
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})


def series(ax, x, y, key, label):
    st = STYLE[key]
    ax.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], label=label,
            markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=3)


# --- tables -----------------------------------------------------------------------------------
def sci(x, digits=1):
    """LaTeX scientific notation: 2.6e-12 -> $2.6\\cdot10^{-12}$; nan -> --."""
    if x is None or not np.isfinite(x):
        return "--"
    m, e = f"{x:.{digits}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def fmt_time(t):
    if t is None or not np.isfinite(t):
        return "--"
    return f"{t:.2g}" if t < 10 else f"{t:.0f}"


def fmt_int(x):
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:,.0f}".replace(",", "\\,")


def fmt_big(x):
    """Factor sizes: 25k, 1.1M."""
    if x is None or not np.isfinite(x):
        return "--"
    if x >= 1e8:
        return f"{x / 1e6:.0f}M"
    if x >= 1e6:
        return f"{x / 1e6:.2g}M"
    return f"{x / 1e3:.0f}k" if x >= 1e4 else fmt_int(x)


def write_table(name, header, rows, csv_rows, csv_header, caption="", colspec=None, groups=None):
    """booktabs fragment results/paper2/<name>.tex (tabular only) and <name>.csv (raw values).
    `groups`: list of (row index, label) inserting a \\midrule + spanning label before that row."""
    colspec = colspec or "l" + "r" * (len(header) - 1)
    lines = [f"% {caption}" if caption else "% generated by paper2/", f"\\begin{{tabular}}{{{colspec}}}",
             "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    gmap = dict(groups or [])
    for i, r in enumerate(rows):
        if i in gmap:
            if i:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{gmap[i]}}}}} \\\\")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))
    with open(OUT / f"{name}.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(csv_header)
        w.writerows(csv_rows)


def work_cells(rows, targets, err="err", unknowns="unknowns"):
    """Per target: (time, unknowns, nnz per row of the run reaching it, factor nnz), then the best
    error and its time.  Returns (latex cells, raw values)."""
    tex, raw = [], []
    for t in targets:
        tt, r = reach(rows, "t_total", t, err)
        if r is None:
            tex += ["--", "--", "--", "--"]
            raw += [None] * 4
            continue
        u = reach(rows, unknowns, t, err)[0]
        f = reach(rows, "factor_nnz", t, err)[0]
        per = r["nnz"] / r["rows"] if "rows" in r else r.get("nnz_per_row", np.nan)
        tex += [fmt_time(tt), fmt_int(u), f"{per:.0f}", fmt_big(f)]
        raw += [tt, u, per, f]
    b = best(rows, err)
    tex += [sci(b[err]), fmt_time(b["t_total"])]
    raw += [b[err], b["t_total"]]
    return tex, raw


def work_header(targets):
    h = []
    for t in targets:
        e = int(round(np.log10(t)))
        h += [f"$t_{{10^{{{e}}}}}$ (s)", "unknowns", "nnz/row", "factor"]
    return h + ["best error", "$t_\\text{best}$ (s)"]


def work_csv_header(targets):
    h = []
    for t in targets:
        h += [f"time_{t:g}", f"unknowns_{t:g}", f"nnz_per_row_{t:g}", f"factor_nnz_{t:g}"]
    return h + ["best_err", "time_best"]
