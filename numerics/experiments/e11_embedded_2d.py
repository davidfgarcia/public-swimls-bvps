"""E11 - why does the embedded variant gain so little in 2-D?

In 1-D the embedded data {y, y', y''} (y'' from the ODE) gain 7-17x over Hermite {y, y'}; on the
square with Poisson-Dirichlet data the 2-D gain was 1.3-2.7x (m = 6) and none at m = 4.  Here the
two data sets are compared on the unit square, tensor bump + boundary rule (1.75h for m = 4, 2.25h
for m = 6, as E6), m = 4 and 6, solver quadrature_bvps/general2d.py (CHOLMOD), on
  smooth      Delta u = f, u = sin(2x + 1) cosh y, Dirichlet (E6's problem)
  robin       the same u with Robin conditions d_n u + u = g on all sides
  layer eps   -eps Delta u + u = f, u = w(x) + w(y) + cos(pi x) cos(pi y),
              w(t) = (exp(-t/sqrt eps) + exp(-(1-t)/sqrt eps)) / (1 + exp(-1/sqrt eps)),
              Dirichlet, eps = 1e-3, 1e-4, 1e-5
n = 9, 17, 25, 33, 49, 65 (and 97 for the layers).  Max nodal error; time = assembly + solve, best
of 3 under 20 s.  Reported: the Hermite / embedded error ratio at equal n, and at equal time (the
Hermite error interpolated log-log at each embedded run's time).

Writes results/paper2/e11_embedded_2d.{csv,log}; resumable.
Run from the repo root:  python3 -m experiments.e11_embedded_2d
"""
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.general2d import solve_square_general
from experiments.e4_sparse2d import F, U

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper2"
C = {4: 1.75, 6: 2.25}
FIELDS = ["problem", "mode", "m", "n", "unknowns", "nnz", "rows", "factor_nnz", "err",
          "t_assembly", "t_solve", "t_total"]


def layer(eps):
    r = np.sqrt(eps)
    c = 1 + np.exp(-1 / r)

    def w(t):
        return ((np.exp(-t / r) + np.exp(-(1 - t) / r)) / c,
                (-np.exp(-t / r) + np.exp(-(1 - t) / r)) / (r * c))

    def ex(x, y):
        (wx, dwx), (wy, dwy) = w(x), w(y)
        cx, cy = np.cos(np.pi * x), np.cos(np.pi * y)
        return (wx + wy + cx * cy, dwx - np.pi * np.sin(np.pi * x) * cy,
                dwy - np.pi * cx * np.sin(np.pi * y))
    return SimpleNamespace(a=-eps, b=1.0, bc="dirichlet", exact=ex,
                           f=lambda x, y: (1 + 2 * eps * np.pi ** 2) * np.cos(np.pi * x)
                           * np.cos(np.pi * y))


PROBLEMS = [
    ("smooth", SimpleNamespace(a=1.0, b=0.0, bc="dirichlet", f=F, exact=U), (9, 17, 25, 33, 49, 65)),
    ("robin", SimpleNamespace(a=1.0, b=0.0, bc=("robin", 1.0), f=F, exact=U), (9, 17, 25, 33, 49, 65)),
] + [(f"layer eps={e:g}", layer(e), (9, 17, 25, 33, 49, 65, 97)) for e in (1e-3, 1e-4, 1e-5)]
METHODS = [("hermite", 4), ("embedded", 4), ("hermite", 6), ("embedded", 6)]


def run(prob, mode, m, n):
    best = None
    for k in range(3):
        t0 = time.perf_counter()
        s = solve_square_general(prob, n, mode, m, c_delta=C[m], cutoff=1e-16,
                                 weight="bump-tensor", adapt={}, method="cholmod")
        t = time.perf_counter() - t0
        if best is None or t < best[0]:
            best = (t, s)
        if t > 20:
            break
    t, s = best
    ex = np.array([prob.exact(*p)[0] for p in s.nodes])
    rows = s.shape[0]
    return dict(n=n, unknowns=s.shape[1], nnz=s.nnz, rows=rows, factor_nnz=s.info["nnz_LU"],
                err=float(np.abs(s.z[0::3] - ex).max()), t_assembly=s.times["rows"],
                t_solve=s.times["solve"], t_total=t)


def at_time(rows, t):
    """log-log interpolated error of a run sequence at wall time t (nan outside its range)."""
    rows = sorted(rows, key=lambda r: r["t_total"])
    ts = np.log([r["t_total"] for r in rows])
    es = np.log([r["err"] for r in rows])
    if not ts[0] <= np.log(t) <= ts[-1]:
        return np.nan
    return float(np.exp(np.interp(np.log(t), ts, es)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "e11_embedded_2d.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["problem"], r["mode"], int(r["m"]), int(r["n"])] = {
                k: (v if k in ("problem", "mode") else float(v)) for k, v in r.items()}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(OUT / "e11_embedded_2d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    res = {}
    for pname, prob, sizes in PROBLEMS:
        for mode, m in METHODS:
            rows = []
            for n in sizes:
                key = (pname, mode, m, n)
                if key in done:
                    r = done[key]
                else:
                    r = run(prob, mode, m, n)
                    r.update(problem=pname, mode=mode, m=m)
                    wr.writerow(r)
                    fo.flush()
                rows.append(r)
                say(f"{pname:15s} {mode:8s} m={m} n={int(r['n']):3d}: err {r['err']:.3e}  unknowns "
                    f"{int(r['unknowns']):6d}  nnz/row {r['nnz'] / r['rows']:5.1f}  time "
                    f"{r['t_total']:8.2f} s")
            res[pname, mode, m] = rows

    say("\n== Hermite / embedded error ratio (> 1: the embedded data are better) ==")
    for pname, _, sizes in PROBLEMS:
        for m in (4, 6):
            H, E = res[pname, "hermite", m], res[pname, "embedded", m]
            eq_n = [h["err"] / e["err"] for h, e in zip(H, E)]
            eq_t = [at_time(H, e["t_total"]) / e["err"] for e in E]
            say(f"{pname:15s} m={m}  equal n ({', '.join(str(n) for n in sizes)}): "
                + " ".join(f"{x:6.2f}" for x in eq_n))
            say(f"{'':15s}      equal time (at the embedded runs):        "
                + " ".join(f"{x:6.2f}" if np.isfinite(x) else "     -" for x in eq_t))
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
