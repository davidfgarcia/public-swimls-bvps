"""E13 - a 3-D convergence demo: SWIMLS collocation for Poisson on the unit ball and the unit cube.
(No timing contest.)

quadrature_bvps/swimls3d.py: the 2-D construction in three variables - tensor bump weight with the
boundary rule (1.75h for Hermite {u, grad u} m = 4, 2.25h for embedded {u, grad u, Delta u} m = 6,
as in 2-D), hard Dirichlet constraints, oversampled collocation, CHOLMOD least squares.

    Delta u = f,  u = sin(2x + 1) cosh(y) e^(z/2)  (Delta u = -2.75 u, not harmonic)

Ball: grid nodes of spacing h = 2/(n - 1) inside, Fibonacci nodes on the sphere, collocation on the
h/2 grid; cube: grid nodes h = 1/(n - 1), 2 x 2 x 2 Gauss points per cell.  Errors: max nodal error
and the max error over a fixed set of 1000 points (seeded, uniform in the domain, evaluated with
the solver's own rows).  Each run in its own process (peak memory is the run's own); sequences stop
when the predicted peak exceeds 6 GB, a run would exceed 25 min, or the error stops improving.
The assembly is Python (one local QR per point; no compiled 3-D engine yet), so times are
indicative.

Writes results/e13_3d.{csv,log}; resumable.  Run from the repo root:  python3 -m experiments.e13_3d
"""
import csv
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

import quadrature_bvps  # noqa: F401
from quadrature_bvps.swimls3d import solve_ball, solve_cube

ROOT = Path(__file__).resolve().parents[1]
MEM_LIMIT = 6.0
TIME_LIMIT = 1500.0
METHODS = [("Hermite {u, grad u} m=4", "hermite", 4, 1.75),
           ("embedded {u, grad u, lap u} m=6", "embedded", 6, 2.25)]
SIZES = {"cube": (5, 7, 9, 11, 13, 17, 21, 25, 29), "ball": (7, 9, 11, 13, 17, 21, 25, 29, 33)}
FIELDS = ["domain", "method", "n", "h", "nodes", "colloc", "unknowns", "rows", "nnz", "factor_nnz",
          "err_nodes", "err_points", "t_rows", "t_solve", "t_total", "peak_GB", "grown_max",
          "frac_grown", "cond_max"]


def exact(x, y, z):
    s, c, e = np.sin(2 * x + 1), np.cos(2 * x + 1), np.exp(z / 2)
    u = s * np.cosh(y) * e
    return u, 2 * c * np.cosh(y) * e, s * np.sinh(y) * e, u / 2


def rhs(x, y, z):
    return -2.75 * exact(x, y, z)[0]


def points(domain, k=1000, seed=13):
    rng = np.random.default_rng(seed)
    if domain == "cube":
        return rng.random((k, 3))
    P = rng.uniform(-1, 1, (4 * k, 3))
    return P[np.linalg.norm(P, axis=1) < 1.0][:k]


def run(domain, mode, m, c, n):
    t0 = time.perf_counter()
    solver = solve_ball if domain == "ball" else solve_cube
    s = solver(rhs, exact, n, mode, m, c_delta=c, adapt={})
    total = time.perf_counter() - t0
    ex = np.array([exact(*p)[0] for p in s.nodes])
    X = points(domain)
    up = s.evaluate(X)
    gr = np.array(s.ev.grown)
    return dict(n=n, h=s.info["h"], nodes=s.info["n_nodes"], colloc=s.info["n_colloc"],
                unknowns=s.shape[1], rows=s.shape[0], nnz=s.nnz, factor_nnz=s.info["nnz_LU"],
                err_nodes=float(np.abs(s.u - ex).max()),
                err_points=float(np.abs(up - exact(*X.T)[0]).max()),
                t_rows=s.times["rows"], t_solve=s.times["solve"], t_total=total,
                peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                grown_max=float(gr.max()), frac_grown=float(np.mean(gr > 1.0)),
                cond_max=float(s.info["cond_max"]))


def main():
    path = ROOT / "results" / "e13_3d.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[r["domain"], r["method"], int(r["n"])] = {
                k: (v if k in ("domain", "method") else float(v)) for k, v in r.items()}
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(ROOT / "results" / "e13_3d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    res = {}
    for domain in ("cube", "ball"):
        for label, mode, m, c in METHODS:
            rows, stall = [], 0
            for n in SIZES[domain]:
                key = (domain, label, n)
                if key in done:
                    r = done[key]
                else:
                    if rows:
                        p = rows[-1]
                        grow = (n - 1) ** 3 / (p["n"] - 1) ** 3
                        if p["peak_GB"] * grow ** 1.4 > MEM_LIMIT or p["t_total"] * grow ** 1.4 > TIME_LIMIT:
                            say(f"{domain:4s} {label:32s} n={n}: skipped (predicted memory "
                                f"{p['peak_GB'] * grow ** 1.4:.1f} GB / time "
                                f"{p['t_total'] * grow ** 1.4:.0f} s over the limit)")
                            break
                    try:
                        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
                            r = ex.submit(run, domain, mode, m, c, n).result()
                    except BrokenProcessPool:
                        say(f"{domain:4s} {label:32s} n={n}: killed (out of memory)")
                        break
                    r.update(domain=domain, method=label)
                    wr.writerow(r)
                    fo.flush()
                say(f"{domain:4s} {label:32s} n={int(r['n']):3d} h={r['h']:.4f}: nodal {r['err_nodes']:.2e}  "
                    f"points {r['err_points']:.2e}  unknowns {int(r['unknowns']):7d}  nnz/row "
                    f"{r['nnz'] / r['rows']:5.0f}  factor {r['factor_nnz'] / 1e6:7.1f}M  rows "
                    f"{r['t_rows']:7.1f} s  solve {r['t_solve']:6.1f} s  peak {r['peak_GB']:.2f} GB  "
                    f"rule: max {r['grown_max']:.2f}, {100 * r['frac_grown']:.1f} % of points")
                best = min((x["err_nodes"] for x in rows), default=np.inf)
                rows.append(r)
                stall = stall + 1 if r["err_nodes"] > 0.5 * best else 0
                if stall >= 2:
                    break
            res[domain, label] = rows
    say("\n== Observed orders (log err ratio / log h ratio between consecutive runs) ==")
    for (domain, label), rows in res.items():
        for key in ("err_nodes", "err_points"):
            o = [np.log(a[key] / b[key]) / np.log(a["h"] / b["h"]) for a, b in zip(rows, rows[1:])]
            say(f"{domain:4s} {label:32s} {key:10s}: " + " ".join(f"{x:5.2f}" for x in o))
    fo.close()
    log.close()


if __name__ == "__main__":
    main()
