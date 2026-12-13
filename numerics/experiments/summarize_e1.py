"""Tables for E1 from results/e1_galerkin_quadrature.csv."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(metric="err_L2"):
    rows = list(csv.DictReader(open(ROOT / "results" / "e1_galerkin_quadrature.csv")))
    T = defaultdict(dict)
    for r in rows:
        T[(r["problem"], int(r["m"]), int(r["n"]))][(r["method"], int(r["G"]), r["cells"])] = r
    cols = [("col", 2, "aligned")] + [(f, G, c) for f, c in (("weak", "aligned"), ("weak", "offset"),
                                                         ("strong", "aligned"))
                                      for G in (2, 4, 8, 16, 24)]
    hdr = ["problem", "m", "n"] + [f"{f[0]}{G}{'o' if c == 'offset' else ''}" for f, G, c in cols]
    print(f"metric: {metric}")
    print(" ".join(f"{h:>8s}" for h in hdr))
    for key in sorted(T, key=lambda k: (k[0], k[1], k[2])):
        vals = [float(T[key][c][metric]) for c in cols]
        print(" ".join([f"{key[0][:8]:>8s}", f"{key[1]:>8d}", f"{key[2]:>8d}"] +
                       [f"{v:8.1e}" for v in vals]))
    # alignment effect: worst ratio offset/aligned over all weak runs
    ratios = []
    for key, d in T.items():
        for (f, G, c), r in d.items():
            if f != "col" and c == "offset":
                ratios.append(float(r[metric]) / float(d[(f, G, "aligned")][metric]))
    ratios = np.array(ratios)
    print(f"offset/aligned ratio: median {np.median(ratios):.2f}, "
          f"5-95% [{np.quantile(ratios, .05):.2f}, {np.quantile(ratios, .95):.2f}]")


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:2]))
