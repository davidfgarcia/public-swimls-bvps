"""E6 - 2-D error versus work: SWIMLS collocation (sparse solver) against the compact 9-point
scheme on the square and isoparametric P2/P3 finite elements on the disk.

Problem: Delta u = f, u = sin(2x + 1) cosh y (as in E4).  Error: the
maximum nodal error over the points that carry unknowns (grid nodes, FE nodes, SWIMLS nodes).

Work measures, all recorded per run:
- wall time, split into assembly and solve (implementation-dependent: SWIMLS assembly is
  Python, the baselines are vectorised NumPy; all solves are CHOLMOD);
- number of unknowns, nonzeros of the system matrix (SWIMLS: the rectangular least-squares
  matrix A; baselines: the square stiffness / difference matrix), nonzeros of the Cholesky
  factor (SWIMLS: of A^T A) - implementation-independent;
- peak memory of the run (its own process).

Each method is refined until two successive refinements no longer improve the error by 2x
(the floating-point floor) or the next run is predicted (peak x (unknowns ratio)^1.15, as measured) to
exceed MEM_LIMIT; a run killed for memory also ends the sequence.  Reported:
1. wall time to reach 1e-6, 1e-8, 1e-10, by log-log interpolation between neighbouring runs
   (never extrapolated), with the split of the run that first reaches the target;
2. the same for unknowns, matrix nonzeros and factor nonzeros;
3. the best error each method reaches within MEM_LIMIT, with its time and memory.
Runs under 20 s are timed best of 3.  SWIMLS: c = delta/h and row cutoff per method from a
preliminary scan of support sizes (not part of this repository);
hard boundary constraints on the disk (E4 part C).

Writes results/e6_error_vs_work_2d.{csv,log}; with the argument `compact`, the compact-support
variant (bump weights + boundary rule, COMPACT below) to results/e6_error_vs_work_2d_compact.*.  Resumable (finished runs in the CSV are kept).
Run from the repo root on an otherwise idle machine:  python3 -m experiments.e6_error_vs_work_2d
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
from quadrature_bvps.baselines2d import fd9_square, fem_disk
from quadrature_bvps.sparse2d import solve_disk, solve_square
from experiments.e4_sparse2d import PROB, F, U

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (1e-6, 1e-8, 1e-10)
MEM_LIMIT = 7.0                                     # GB

# label, kind, args, sizes (n for grids / SWIMLS, refinement level for FEM)
PLAN = {
    "square": [
        ("compact 9-point FD", "fd9", (), (9, 17, 33, 65, 129, 257, 513, 1025)),
        ("SWIMLS {u, grad u} m=4", "swimls", ("hermite", 4, 0.625, 1e-8),
         (9, 13, 17, 25, 33, 49, 65, 97, 129, 161, 193, 225)),
        ("SWIMLS + PDE m=6", "swimls", ("embedded", 6, 0.875, 1e-8),
         (5, 7, 9, 13, 17, 25, 33, 49, 65, 97)),
    ],
    "disk": [
        ("isoparametric P2 FEM", "fem", (2,), (2, 3, 4, 5, 6, 7, 8, 9)),
        ("isoparametric P3 FEM", "fem", (3,), (2, 3, 4, 5, 6, 7, 8)),
        ("SWIMLS {u, grad u} m=4", "swimls", ("hermite", 4, 0.625, 1e-8),
         (13, 17, 25, 33, 49, 73, 97, 129, 161, 193, 225)),
        ("SWIMLS + PDE m=6", "swimls", ("embedded", 6, 0.875, 1e-8),
         (9, 13, 17, 25, 33, 49, 73, 97, 129, 161, 193)),
    ],
}
FIELDS = ["domain", "method", "size", "unknowns", "rows", "nnz", "factor_nnz", "err", "t_assembly",
          "t_solve", "t_total", "peak_GB"]


def run(domain, kind, args, size):
    t0 = time.perf_counter()
    if kind == "swimls":
        mode, m, c, cut = args[:4]
        weight = args[4] if len(args) > 4 else "gauss"
        adapt = dict(rows=1.5, cond=1e8) if len(args) > 5 and args[5] else None
        if adapt is not None and len(args) > 6:
            adapt["box"] = args[6]
        if domain == "square":
            s = solve_square(PROB, size, mode, m, c_delta=c, cutoff=cut, method="cholmod",
                             weight=weight, adapt=adapt)
        else:
            s = solve_disk(F, U, size, mode, m, c_delta=c, cutoff=cut, method="cholmod",
                           weight=weight, adapt=adapt,
                           hard=True)
        total = time.perf_counter() - t0
        ex = np.array([U(*p)[0] for p in s.nodes])
        out = dict(err=np.max(np.abs(s.z.reshape(-1, 3)[:, 0] - ex)), unknowns=s.shape[1],
                   rows=s.shape[0],
                   nnz=s.nnz, factor_nnz=s.info["nnz_LU"], t_assembly=s.times["rows"],
                   t_solve=s.times["solve"], t_total=total)
    else:
        b = fd9_square(F, U, size) if kind == "fd9" else fem_disk(F, U, args[0], size)
        total = time.perf_counter() - t0
        out = dict(err=np.max(np.abs(b.values - U(*b.points.T)[0])), unknowns=b.unknowns,
                   rows=b.unknowns,
                   nnz=b.nnz, factor_nnz=b.factor_nnz, t_assembly=b.times["assembly"],
                   t_solve=b.times["solve"], t_total=total)
    out["peak_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return out


def timed(*args):
    """Run in a fresh process (its own peak memory); best of 3 if it is quick."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        best = ex.submit(run, *args).result()
    if best["t_total"] < 20:
        for _ in range(2):
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
                r = ex.submit(run, *args).result()
            if r["t_total"] < best["t_total"]:
                best = r
    return best


def reach(rows, key, target):
    """Interpolated value of `key` at which the error reaches `target` (log-log, increasing
    work), and the first run that reaches it."""
    rows = sorted(rows, key=lambda r: r[key])
    if not rows:
        return np.nan, None
    if rows[0]["err"] <= target:
        return rows[0][key], rows[0]
    for a, b in zip(rows, rows[1:]):
        if a["err"] > target >= b["err"]:
            s = np.log(target / a["err"]) / np.log(b["err"] / a["err"])
            return np.exp(np.log(a[key]) + s * np.log(b[key] / a[key])), b
    return np.nan, None


# Compact-support variant (the paper): bump weights with the boundary rule -
# interior delta everywhere, enlarged near the boundary until the local fit has >= 1.5 dim P_m
# rows and cond G < 1e8.  (shape, interior delta/h) per method, set from a preliminary
# scan of supports and boundary rules (not part of this repository).
# Its best rule settings (square, n = 33 and 65): tensor 1.75h (m = 4), 2.25h (m = 6);
# circular 1.75h (m = 4), 2.0h (m = 6), used on the disk (circular supports there).
COMPACT = {("square", 4): ("bump-tensor", 1.75), ("square", 6): ("bump-tensor", 2.25),
           ("disk", 4): ("bump", 1.75), ("disk", 6): ("bump", 2.0)}


def compact_plan():
    plan = {}
    for dom, lst in PLAN.items():
        plan[dom] = []
        for label, kind, args, sizes in lst:
            if kind == "swimls":
                mode, m = args[:2]
                weight, c = COMPACT[dom, m]
                if c is None:
                    raise SystemExit("set COMPACT first")
                shape = "tensor" if weight == "bump-tensor" else "circular"
                label = f"{label}, {shape} bump {c:g}h + rule"
                args = (mode, m, c, 1e-16, weight, True)
            plan[dom].append((label, kind, args, sizes))
    return plan


def disk_tensor_plan():
    """Disk only: tensor bump + rule (box [-1, 1]^2 for the boundary-crossing test), with the
    FEM rows of the compact run.  Added after the circular bump turned out to depend strongly on
    the collocation-point placement (RESULTS E6)."""
    plan = {"disk": []}
    for label, kind, args, sizes in PLAN["disk"]:
        if kind == "swimls":
            mode, m = args[:2]
            c = {4: 1.75, 6: 2.25}[m]
            label = f"{label}, tensor bump {c:g}h + rule"
            args = (mode, m, c, 1e-16, "bump-tensor", True, (-1.0, 1.0))
        plan["disk"].append((label, kind, args, sizes))
    return plan


def main(variant="gauss"):
    global PLAN
    name = "e6_error_vs_work_2d" + {"gauss": "", "compact": "_compact",
                                     "disk-tensor": "_compact_disk_tensor"}[variant]
    extra = {}
    if variant == "compact":
        PLAN = compact_plan()
    elif variant == "disk-tensor":
        PLAN = disk_tensor_plan()
        extra = ROOT / "results" / "e6_error_vs_work_2d_compact.csv"   # reuse its FEM rows
    path = ROOT / "results" / f"{name}.csv"
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            r = {k: (v if k in ("domain", "method") else float(v)) for k, v in r.items()}
            done[r["domain"], r["method"], int(r["size"])] = r
    if extra and extra.exists():            # FEM rows reused from another run (not rewritten)
        for r in csv.DictReader(open(extra)):
            if "FEM" in r["method"]:
                r = {k: (v if k in ("domain", "method") else float(v)) for k, v in r.items()}
                done.setdefault((r["domain"], r["method"], int(r["size"])), r)
    fields = FIELDS
    if path.exists():                       # keep an existing file's columns (older: no rows)
        with open(path) as fh:
            fields = next(csv.reader(fh), FIELDS)
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=fields, extrasaction="ignore")
    if new:
        wr.writeheader()
    log = open(ROOT / "results" / f"{name}.log", "w")      # rewritten: done rows are re-listed

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    results = {}
    for dom, plan in PLAN.items():
        for label, kind, args, sizes in plan:
            rows, stall = [], 0
            for size in sizes:
                key = (dom, label, size)
                if key in done:
                    r = done[key]
                else:
                    if rows:
                        p = rows[-1]
                        grow = (4.0 ** (size - p["size"]) if kind == "fem"
                                else (size / p["size"]) ** 2)        # unknowns ratio
                        if p["peak_GB"] * grow ** 1.15 > MEM_LIMIT:
                            say(f"{dom:6s} {label:24s} size {size}: skipped, predicted peak "
                                f"{p['peak_GB'] * grow ** 1.15:.1f} GB > {MEM_LIMIT} GB")
                            break
                    try:
                        r = timed(dom, kind, args, size)
                    except BrokenProcessPool:
                        say(f"{dom:6s} {label:24s} size {size}: killed (out of memory)")
                        break
                    r.update(domain=dom, method=label, size=size)
                    wr.writerow(r)
                    fo.flush()
                say(f"{dom:6s} {label:24s} size {int(size):4d}: err {r['err']:.3e}  unknowns "
                    f"{int(r['unknowns']):8d}  nnz {r['nnz'] / 1e6:7.2f}M"
                    + (f" ({r['nnz'] / r['rows']:5.1f}/row)" if r.get('rows') else "")
                    + "  factor "
                    f"{r['factor_nnz'] / 1e6:7.2f}M  assembly {r['t_assembly']:8.3f} s  solve "
                    f"{r['t_solve']:8.3f} s  total {r['t_total']:8.3f} s  peak "
                    f"{r['peak_GB']:.2f} GB")
                best = min((x["err"] for x in rows), default=np.inf)
                rows.append(r)
                stall = stall + 1 if r["err"] > 0.5 * best else 0
                if stall >= 2:
                    break
            results[dom, label] = rows

    say("\n== Work to reach a target error (log-log interpolation between runs) ==")
    for dom in PLAN:
        for target in TARGETS:
            say(f"\n{dom}, error {target:g}:   wall time [assembly / solve of the run reaching "
                f"it] | unknowns | matrix nnz | factor nnz")
            for (d, label), rows in results.items():
                if d != dom:
                    continue
                t, r = reach(rows, "t_total", target)
                if r is None:
                    say(f"  {label:24s} not reached (best {min(x['err'] for x in rows):.1e})")
                    continue
                w = [reach(rows, k, target)[0] for k in ("unknowns", "nnz", "factor_nnz")]
                say(f"  {label:24s} {t:9.3f} s [{r['t_assembly']:.3f} / {r['t_solve']:.3f}] | "
                    f"{w[0]:10.0f} | {w[1]:12.0f} | {w[2]:12.0f}")
    say(f"\n== Best error reached within {MEM_LIMIT:g} GB (each sequence stops at the "
        "floating-point floor or the memory limit) ==")
    for (dom, label), rows in results.items():
        r = min(rows, key=lambda x: x["err"])
        say(f"  {dom:6s} {label:24s} err {r['err']:.2e} at size {int(r['size'])}: "
            f"{r['t_total']:.2f} s, {int(r['unknowns'])} unknowns, factor "
            f"{r['factor_nnz'] / 1e6:.1f}M, peak {r['peak_GB']:.2f} GB")
    fo.close()
    log.close()


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "gauss")     # gauss | compact | disk-tensor
