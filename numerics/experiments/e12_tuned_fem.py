"""E12 (Q-E12) - FEM comparison on the disk: compiled SWIMLS assembly against a
tuned high-order finite element code (NGSolve), on one machine, single-threaded.

Problem (as E6): Delta u = f on the unit disk, u = sin(2x + 1) cosh y, Dirichlet data.

Methods
- SWIMLS {u, grad u} m = 4 and SWIMLS + PDE m = 6, tensor bump + boundary rule (the E6
  `disk-tensor` setting, the paper), hard boundary constraints, CHOLMOD semi-normal equations,
  with the compiled row assembly (`quadrature_bvps/rows2d_numba.py`, engine="numba");
- NGSolve H1 P_p, p = 2..8, on OCC unit-disk meshes with maxh = 0.5 / 2^level (a new netgen
  mesh per level: uniform h-refinement with shape-regular meshes; nested refinement of the
  maxh = 0.5 mesh is run in `validate` for comparison), the geometry curved to order p
  (mesh.Curve(p)), static condensation (condense=True), direct solve of the condensed
  system with NGSolve's `sparsecholesky` (option --inverse; umfpack also available;
  pardiso needs MKL, absent on Apple Silicon);
- NGSolve p-version (fixed mesh, increasing p): maxh = 0.5 and 0.25, p = 2, 3, ..., up to the
  floor (for this analytic solution the natural hp choice; adaptive h-refinement would not help);
- the E6 baseline (`baselines2d.fem_disk`, isoparametric P2/P3 with scikit-fem + CHOLMOD) on
  the same machine, for continuity with E6.

Error measures (both recorded for every run)
- err_nodes: max nodal error at the points carrying the unknowns, as E6 (SWIMLS nodes; for
  NGSolve, whose basis is hierarchical, the P_p Lagrange lattice points of every curved
  element, i.e. the nodes a nodal P_p element would have; for fem_disk its nodes);
- err_fixed: max error on a common fixed set of NFIX points (a Kronecker / R2 sequence mapped
  to the disk of radius 0.98 - inside every curved mesh, never on a grid node), identical for
  all methods.

Work measures (as E6): wall time split into t_mesh (FEM mesh + curving; 0 for SWIMLS),
t_assembly, t_solve, t_total; unknowns (free dofs; for NGSolve also the size of the condensed
global system, `unknowns_global`); system matrix nonzeros; factor nonzeros where the solver
reports them (CHOLMOD); peak memory of the run (its own process).  Numba compilation is done
in a warm-up solve before the timed one and is not counted (it is cached on disk).

Protocol (as E6): every run in a fresh process; runs under 20 s are timed best of 3; each
sequence stops when two successive refinements no longer improve err_nodes by 2x (the floor),
or when the next run is predicted (peak x (unknowns ratio)^1.15) to exceed --mem-limit GB
(default 12), or when a run is killed.  Reported: time / unknowns / nnz to reach 1e-6, 1e-8,
1e-10 by log-log interpolation (never extrapolated), for both error measures, and the best
error within the memory limit.  All BLAS / OpenMP / numba / NGSolve thread counts are 1.

Stages: check (numba vs Python assembly on the E6 disk runs: errors against
results/e6_error_vs_work_2d_compact_disk_tensor.csv and the assembly speed-up), validate
(NGSolve P2/P3 against E6's P2/P3 at equal mesh size), sweep (the timed comparison), report.

Writes results/e12_tuned_fem{_quick}.{csv,log}, e12_numba_check{_quick}.csv and
e12_machine{_quick}.json.  Resumable (finished runs in the CSVs are kept).

    python3 -m experiments.e12_tuned_fem --quick        # < 3 min, end-to-end test
    python3 -m experiments.e12_tuned_fem                # full run, target <= 4 h
    python3 -m experiments.e12_tuned_fem --mem-limit 20 --stages sweep report
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse          # noqa: E402
import csv               # noqa: E402
import json              # noqa: E402
import multiprocessing as mp   # noqa: E402
import platform          # noqa: E402
import resource          # noqa: E402
import subprocess        # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from concurrent.futures import ProcessPoolExecutor   # noqa: E402
from concurrent.futures.process import BrokenProcessPool   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGETS = (1e-6, 1e-8, 1e-10)
NFIX = 20000
E6CSV = ROOT / "results" / "e6_error_vs_work_2d_compact_disk_tensor.csv"
E6FEM = ROOT / "results" / "e6_error_vs_work_2d_compact.csv"
ADAPT = dict(rows=1.5, cond=1e8, box=(-1.0, 1.0))
SWIMLS = {4: ("hermite", 1.75), 6: ("embedded", 2.25)}        # mode, interior delta / h


def U(x, y):
    return (np.sin(2 * x + 1) * np.cosh(y), 2 * np.cos(2 * x + 1) * np.cosh(y),
            np.sin(2 * x + 1) * np.sinh(y))


def F(x, y):
    return -3 * np.sin(2 * x + 1) * np.cosh(y)


def fixed_points(n=NFIX, radius=0.98):
    """Common evaluation set: R2 (Kronecker) sequence in [0,1]^2, area-uniform map to the
    disk of the given radius."""
    g = 1.32471795724474602596                       # plastic number
    k = np.arange(1, n + 1)
    a = (0.5 + k / g) % 1.0
    b = (0.5 + k / g ** 2) % 1.0
    r, th = radius * np.sqrt(a), 2 * np.pi * b
    return np.c_[r * np.cos(th), r * np.sin(th)]


def peak_gb():
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return m / 1e9 if sys.platform == "darwin" else m / 1e6    # bytes on macOS, KiB on Linux


# --------------------------------------------------------------------------- one run
def _swimls(m, n, engine, warm=True, fixed=True):
    import quadrature_bvps  # noqa: F401
    from quadrature_bvps.sparse2d import solve_disk
    mode, c = SWIMLS[m]
    kw = dict(c_delta=c, cutoff=1e-16, method="cholmod", weight="bump-tensor", adapt=ADAPT,
              hard=True, engine=engine)
    if warm and engine == "numba":
        solve_disk(F, U, 9, mode, m, **kw)               # compile / load the numba cache
    t0 = time.perf_counter()
    s = solve_disk(F, U, n, mode, m, **kw)
    total = time.perf_counter() - t0
    ex = U(s.nodes[:, 0], s.nodes[:, 1])[0]
    out = dict(err_nodes=float(np.max(np.abs(s.z.reshape(-1, 3)[:, 0] - ex))),
               unknowns=s.shape[1], unknowns_global=s.shape[1], rows=s.shape[0], nnz=s.nnz,
               factor_nnz=s.info["nnz_LU"], t_mesh=0.0, t_assembly=s.times["rows"],
               t_solve=s.times["solve"] + s.times.get("matrix", 0.0), t_total=total,
               h=s.h)
    # common evaluation set (not timed): u_h = value rows . data
    out["err_fixed"] = np.nan
    if not fixed:
        return out
    P = fixed_points()
    if engine == "numba":
        ptr, keep, R = s.evaluator.batch(P, ("u",))
        rid = np.repeat(np.arange(len(P)), np.diff(ptr))
        uh = np.bincount(rid, R["u"] * s.data[keep], minlength=len(P))
    else:
        uh = np.array([v["u"] @ s.data[k] for k, v in (s.evaluator.rows(p, ("u",)) for p in P)])
    out["err_fixed"] = float(np.max(np.abs(uh - U(P[:, 0], P[:, 1])[0])))
    return out


_GEO = {}


def _ngsolve(p, level, maxh, inverse, mesh_mode="fresh"):
    """mesh_mode "fresh": a new netgen mesh with maxh / 2^level (shape-regular at every
    level); "refine": the maxh mesh refined `level` times (mesh.Refine(), nested, the new
    boundary vertices projected onto the circle; keeps the coarse mesh's element shapes)."""
    import ngsolve as ng
    from netgen.occ import Circle, OCCGeometry
    ng.SetNumThreads(1)
    t0 = time.perf_counter()
    geo = OCCGeometry(Circle((0, 0), 1).Face(), dim=2)
    if mesh_mode == "fresh":
        mesh = ng.Mesh(geo.GenerateMesh(maxh=maxh / 2 ** level))
    else:
        mesh = ng.Mesh(geo.GenerateMesh(maxh=maxh))
        for _ in range(level):
            mesh.Refine()
    mesh.Curve(p)
    t1 = time.perf_counter()
    uex = ng.sin(2 * ng.x + 1) * ng.cosh(ng.y)
    f = -3 * ng.sin(2 * ng.x + 1) * ng.cosh(ng.y)
    fes = ng.H1(mesh, order=p, dirichlet=".*")
    u, v = fes.TnT()
    a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx, condense=True)
    L = ng.LinearForm(-f * v * ng.dx(bonus_intorder=p))
    a.Assemble()
    L.Assemble()
    gfu = ng.GridFunction(fes)
    gfu.Set(uex, ng.BND)
    t2 = time.perf_counter()
    r = L.vec.CreateVector()
    r.data = L.vec - a.mat * gfu.vec
    r.data += a.harmonic_extension_trans * r
    inv = a.mat.Inverse(fes.FreeDofs(True), inverse=inverse)
    gfu.vec.data += inv * r
    gfu.vec.data += a.harmonic_extension * gfu.vec
    gfu.vec.data += a.inner_solve * r
    t3 = time.perf_counter()
    # P_p Lagrange lattice points of every (curved) element
    lat = [(i / p, j / p) for i in range(p + 1) for j in range(p + 1 - i)]
    mips = mesh.MapToAllElements(ng.IntegrationRule(lat, [0.0] * len(lat)), ng.VOL)
    X, Y = np.asarray(ng.x(mips)).ravel(), np.asarray(ng.y(mips)).ravel()
    en = np.abs(np.asarray(gfu(mips)).ravel() - U(X, Y)[0])
    err_nodes = float(en.max())
    # without the boundary nodes (Set(uex, BND) projects the Dirichlet data, so unlike the
    # nodal interpolation of fem_disk the boundary nodes carry an error)
    err_int = float(en[np.hypot(X, Y) < 1 - 1e-9].max())
    P = fixed_points()
    mp_ = mesh(P[:, 0], P[:, 1])
    if np.any(mp_["nr"] < 0):
        raise RuntimeError("a fixed evaluation point lies outside the curved mesh")
    err_fixed = float(np.max(np.abs(np.asarray(gfu(mp_)).ravel() - U(P[:, 0], P[:, 1])[0])))
    free = fes.FreeDofs()
    # edge lengths from the elements (mesh.edges also lists the coarse levels' edges)
    V = np.array([v.point for v in mesh.vertices])
    T = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(ng.VOL)])
    L = np.hypot(*(V[T] - V[np.roll(T, 1, axis=1)]).reshape(-1, 2).T)
    return dict(err_nodes=err_nodes, err_nodes_interior=err_int, err_fixed=err_fixed,
                unknowns=int(sum(free)),
                unknowns_global=int(sum(fes.FreeDofs(True))), rows=int(sum(free)),
                nnz=int(a.mat.nze), factor_nnz=np.nan, t_mesh=t1 - t0, t_assembly=t2 - t1,
                t_solve=t3 - t2, t_total=t3 - t0, h=float(L.mean()), h_max=float(L.max()),
                elements=mesh.ne)


def _skfem(k, level):
    import quadrature_bvps  # noqa: F401
    from quadrature_bvps.baselines2d import fem_disk
    t0 = time.perf_counter()
    b = fem_disk(F, U, k, level)
    total = time.perf_counter() - t0
    out = dict(err_nodes=float(np.max(np.abs(b.values - U(*b.points.T)[0]))),
               unknowns=b.unknowns, unknowns_global=b.unknowns, rows=b.unknowns, nnz=b.nnz,
               factor_nnz=b.factor_nnz, t_mesh=0.0, t_assembly=b.times["assembly"],
               t_solve=b.times["solve"], t_total=total)
    # fixed set: locate each point in the curved mesh by Newton on the element map (P_k)
    out["err_fixed"] = _skfem_fixed(b, k)
    return out


def _skfem_fixed(b, k):
    """Max error of the fem_disk solution on the fixed set: each point is located in the
    curved mesh by Newton on the P_k element maps, trying the cells with the nearest
    centroids in turn (vectorised over the points)."""
    from scipy.spatial import cKDTree
    from quadrature_bvps.baselines2d import _monomial_grads, _monomials, _ref_nodes
    ref = _ref_nodes(k)
    Cinv = np.linalg.inv(_monomials(k, ref[:, 1], ref[:, 2]))
    Xc = b.points[b.cells]                                 # (nc, nl, 2)
    P = fixed_points()
    _, cand = cKDTree(Xc[:, :3].mean(axis=1)).query(P, k=12)
    uh = np.full(len(P), np.nan)
    todo = np.arange(len(P))
    for j in range(cand.shape[1]):
        if not len(todo):
            break
        V = Xc[cand[todo, j]]                               # (nt, nl, 2)
        xi = np.full((len(todo), 2), 1.0 / 3.0)
        for _ in range(40):
            phi = _monomials(k, xi[:, 0], xi[:, 1]) @ Cinv  # (nt, nl)
            Dx, Dy = _monomial_grads(k, xi[:, 0], xi[:, 1])
            gx = np.einsum("tl,tle->te", Dx @ Cinv, V)       # dx/dxi
            gy = np.einsum("tl,tle->te", Dy @ Cinv, V)       # dx/deta
            J = np.stack([gx, gy], axis=-1)                  # J[t, e, d] = dx_e / dxi_d
            r = np.einsum("tl,tle->te", phi, V) - P[todo]
            d = np.linalg.solve(J, r[..., None])[..., 0]
            xi = np.clip(xi - d, -2.0, 3.0)
            if np.abs(d).max() < 1e-14:
                break
        ok = (xi.min(axis=1) >= -1e-10) & (xi.sum(axis=1) <= 1 + 1e-10)
        phi = _monomials(k, xi[:, 0], xi[:, 1]) @ Cinv
        vals = np.einsum("tl,tl->t", phi, b.values[b.cells[cand[todo, j]]])
        uh[todo[ok]] = vals[ok]
        todo = todo[~ok]
    if len(todo):
        raise RuntimeError(f"{len(todo)} fixed points not located in the fem_disk mesh")
    return float(np.max(np.abs(uh - U(P[:, 0], P[:, 1])[0])))


def run(kind, args, size):
    if kind == "swimls":
        out = _swimls(args[0], size, args[1], fixed=len(args) < 3 or args[2])
    elif kind == "ngsolve":
        p, level, maxh, inverse = (size, args[0], args[1], args[2]) if args[3] == "p" else \
            (args[0], size, args[1], args[2])
        out = _ngsolve(p, level, maxh, inverse, args[4] if len(args) > 4 else "fresh")
    else:
        out = _skfem(args[0], size)
    out["peak_GB"] = peak_gb()
    return out


def timed(kind, args, size, repeat=True):
    """Fresh process per run; best of 3 when it takes under 20 s."""
    def once():
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            return ex.submit(run, kind, args, size).result()
    best = once()
    if repeat and best["t_total"] < 20:
        for _ in range(2):
            r = once()
            if r["t_total"] < best["t_total"]:
                best = r
    return best


# --------------------------------------------------------------------------- plan
def plan(quick, inverse):
    sw = {4: (13, 17, 25, 33, 49, 73, 97, 129, 161, 193, 225),
          6: (9, 13, 17, 25, 33, 49, 73, 97, 129, 161, 193)}
    if quick:
        sw = {4: (13, 25), 6: (9, 17, 25)}
    P = []
    for m in (4, 6):
        lbl = ("SWIMLS {u, grad u} m=4" if m == 4 else "SWIMLS + PDE m=6") + \
            f", tensor bump {SWIMLS[m][1]:g}h + rule (numba)"
        P.append((lbl, "swimls", (m, "numba"), sw[m], "n"))
    for p in (range(2, 9) if not quick else (2, 3, 5, 8)):
        levels = tuple(range(0, 10)) if not quick else ((1, 2, 3) if p <= 3 else (0, 1))
        P.append((f"NGSolve P{p}, h = 0.5/2^level ({inverse})", "ngsolve",
                  (p, 0.5, inverse, "h"), levels, "level"))
    for lev in ((0, 1) if not quick else (0,)):
        ps = tuple(range(2, 21)) if not quick else (2, 5, 8)
        P.append((f"NGSolve p-version, maxh {0.5 / 2 ** lev:g} ({inverse})", "ngsolve",
                  (lev, 0.5, inverse, "p"), ps, "p"))
    for k in (2, 3):
        P.append((f"isoparametric P{k} FEM (skfem, E6)", "skfem", (k,),
                  tuple(range(2, 10 if k == 2 else 9)) if not quick else (2, 3), "level"))
    return P


def grow_ratio(kind, args, size, prev):
    if kind == "swimls":
        return (size / prev) ** 2
    if kind == "ngsolve" and args[3] == "p":
        return ((size + 1) * (size + 2)) / ((prev + 1) * (prev + 2))
    return 4.0 ** (size - prev)


FIELDS = ["method", "kind", "size", "size_name", "unknowns", "unknowns_global", "rows", "nnz",
          "factor_nnz", "err_nodes", "err_nodes_interior", "err_fixed", "t_mesh", "t_assembly", "t_solve", "t_total",
          "peak_GB", "h", "h_max", "elements"]


def _load(path):
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            for k, v in r.items():
                if k not in ("method", "kind", "size_name"):
                    r[k] = float(v) if v not in ("", None) else np.nan
            done[r["method"], int(r["size"])] = r
    return done


def machine_info():
    info = dict(platform=platform.platform(), machine=platform.machine(),
                python=sys.version.split()[0], logical_cores=os.cpu_count())
    try:
        if sys.platform == "darwin":
            q = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True,
                                         text=True).stdout.strip()
            info.update(cpu=q("machdep.cpu.brand_string"), physical_cores=int(q("hw.physicalcpu")),
                        perf_cores=q("hw.perflevel0.physicalcpu"),
                        ram_GB=int(q("hw.memsize")) / 2 ** 30,
                        os=f"macOS {platform.mac_ver()[0]}")
        else:
            cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                   if l.startswith("model name")]
            mem = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0]
            info.update(cpu=cpu[0] if cpu else platform.processor(),
                        ram_GB=int(mem.split()[1]) / 2 ** 20, os=platform.platform())
    except Exception as exc:                                 # pragma: no cover
        info["info_error"] = repr(exc)
    from importlib.metadata import PackageNotFoundError, version
    pk = {}
    for name in ("numpy", "scipy", "numba", "llvmlite", "ngsolve", "netgen-mesher",
                 "scikit-sparse", "scikit-fem", "threadpoolctl"):
        try:
            pk[name] = version(name)
        except PackageNotFoundError:
            pk[name] = None
    info["packages"] = pk
    try:
        import numpy
        cfg = numpy.show_config(mode="dicts")
        info["numpy_blas"] = cfg.get("Build Dependencies", {}).get("blas", {}).get("name")
    except Exception:
        pass
    info["threads"] = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
    info["ngsolve_threads"] = 1
    return info


# --------------------------------------------------------------------------- stages
def stage_check(quick, out, say):
    """numba vs Python assembly on the E6 disk tensor-bump runs."""
    ref = {}
    for r in csv.DictReader(open(E6CSV)):
        ref[6 if r["method"].startswith("SWIMLS + PDE") else 4, int(r["size"])] = float(r["err"])
    # both engines up to n = 73 (Python: 16-25 s per run); larger n: the sweep's numba runs are
    # compared with the E6 errors in `validate`
    sizes = {4: (13, 25), 6: (9, 17)} if quick else \
        {4: (13, 17, 25, 33, 49, 73), 6: (9, 13, 17, 25, 33, 49, 73)}
    path = out("e12_numba_check", ".csv")
    fields = ["m", "n", "err_numba", "err_python", "err_e6csv", "rel_diff_e6", "abs_diff_e6",
              "t_asm_numba", "t_asm_python", "speedup_asm", "t_solve"]
    done = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            done[int(r["m"]), int(r["n"])] = r
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=fields)
    if new:
        wr.writeheader()
    say("\n== check: compiled (numba) vs Python SWIMLS assembly, E6 disk tensor-bump runs ==")
    for m in (4, 6):
        for n in sizes[m]:
            if (m, n) in done:
                r = done[m, n]
            else:
                a = timed("swimls", (m, "numba", False), n, not quick)
                b = timed("swimls", (m, "python", False), n, not quick)
                e6 = ref.get((m, n), np.nan)
                r = dict(m=m, n=n, err_numba=a["err_nodes"], err_python=b["err_nodes"],
                         err_e6csv=e6, rel_diff_e6=abs(a["err_nodes"] - e6) / e6,
                         abs_diff_e6=abs(a["err_nodes"] - e6),
                         t_asm_numba=a["t_assembly"], t_asm_python=b["t_assembly"],
                         speedup_asm=b["t_assembly"] / a["t_assembly"], t_solve=a["t_solve"])
                wr.writerow(r)
                fo.flush()
            r = {k: float(v) for k, v in r.items()}
            say(f"  m={int(r['m'])} n={int(r['n']):4d}  err numba {r['err_numba']:.15e}  python "
                f"{r['err_python']:.15e}  E6 csv {r['err_e6csv']:.15e}  diff rel "
                f"{r['rel_diff_e6']:.1e} abs {r['abs_diff_e6']:.1e}  assembly numba {r['t_asm_numba']:8.3f} s  python "
                f"{r['t_asm_python']:8.3f} s  speed-up {r['speedup_asm']:5.1f}x  solve "
                f"{r['t_solve']:.3f} s")
    fo.close()


def run_sequences(P, path, mem_limit, say, repeat=True):
    done = _load(path)
    new = not path.exists()
    fo = open(path, "a", newline="")
    wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        wr.writeheader()
    results = {}
    for label, kind, args, sizes, sname in P:
        rows, stall = [], 0
        for size in sizes:
            if (label, size) in done:
                r = done[label, size]
            else:
                if rows:
                    p = rows[-1]
                    g = grow_ratio(kind, args, size, int(p["size"]))
                    if p["peak_GB"] * g ** 1.15 > mem_limit:
                        say(f"  {label}: {sname} {size} skipped, predicted peak "
                            f"{p['peak_GB'] * g ** 1.15:.1f} GB > {mem_limit:g} GB")
                        break
                try:
                    r = timed(kind, args, size, repeat)
                except BrokenProcessPool:
                    say(f"  {label}: {sname} {size} killed (out of memory?)")
                    break
                except Exception as exc:
                    say(f"  {label}: {sname} {size} failed: {exc!r}")
                    break
                r.update(method=label, kind=kind, size=size, size_name=sname)
                wr.writerow(r)
                fo.flush()
            say(f"  {label:52s} {sname} {int(r['size']):3d}: err nodes {r['err_nodes']:.3e} "
                f"fixed {r['err_fixed']:.3e}  unknowns {int(r['unknowns']):8d} "
                f"(global {int(r['unknowns_global']):8d})  nnz {r['nnz'] / 1e6:7.2f}M  "
                f"mesh {r['t_mesh']:7.3f}  asm {r['t_assembly']:8.3f}  solve {r['t_solve']:8.3f}"
                f"  total {r['t_total']:8.3f} s  peak {r['peak_GB']:.2f} GB")
            best = min((x["err_nodes"] for x in rows), default=np.inf)
            rows.append(r)
            stall = stall + 1 if r["err_nodes"] > 0.5 * best else 0
            if stall >= 2:
                break
        results[label] = rows
    fo.close()
    return results


def reach(rows, key, target, ekey):
    rows = sorted(rows, key=lambda r: r[key])
    if not rows:
        return np.nan, None
    if rows[0][ekey] <= target:
        return rows[0][key], rows[0]
    for a, b in zip(rows, rows[1:]):
        if a[ekey] > target >= b[ekey]:
            s = np.log(target / a[ekey]) / np.log(b[ekey] / a[ekey])
            return np.exp(np.log(a[key]) + s * np.log(b[key] / a[key])), b
    return np.nan, None


def report(results, mem_limit, say):
    for ekey in ("err_nodes", "err_fixed"):
        say(f"\n== Work to reach a target {ekey} (log-log interpolation between runs) ==")
        for target in TARGETS:
            say(f"\n{ekey} {target:g}:  wall time [mesh / assembly / solve of the run reaching it]"
                " | unknowns | global unknowns | matrix nnz")
            for label, rows in results.items():
                if not rows:
                    continue
                # error is not monotone in time across a stall; use the rows up to the best
                t, r = reach(rows, "t_total", target, ekey)
                if r is None:
                    say(f"  {label:52s} not reached (best {min(x[ekey] for x in rows):.1e})")
                    continue
                w = [reach(rows, k, target, ekey)[0] for k in ("unknowns", "unknowns_global", "nnz")]
                say(f"  {label:52s} {t:9.3f} s [{r['t_mesh']:.3f} / {r['t_assembly']:.3f} / "
                    f"{r['t_solve']:.3f}] | {w[0]:10.0f} | {w[1]:10.0f} | {w[2]:12.0f}")
    say(f"\n== Best error within {mem_limit:g} GB ==")
    for label, rows in results.items():
        if not rows:
            continue
        r = min(rows, key=lambda x: x["err_nodes"])
        say(f"  {label:52s} err nodes {r['err_nodes']:.2e} (fixed {r['err_fixed']:.2e}) at "
            f"{r['size_name']} {int(r['size'])}: {r['t_total']:.2f} s, {int(r['unknowns'])} "
            f"unknowns, peak {r['peak_GB']:.2f} GB")


def validate(results, say, quick):
    """NGSolve P2/P3 (uniform h) against E6's P2/P3 at equal mesh size h = mean edge length
    (straight-sided triangles; both meshes are quasi-uniform), E6 errors interpolated log-log
    in h."""
    from skfem import MeshTri1
    e6 = {}
    for r in csv.DictReader(open(E6FEM)):
        if "FEM" in r["method"]:
            k = 2 if "P2" in r["method"] else 3
            lev = int(r["size"])
            m = MeshTri1.init_circle(lev)
            L = np.hypot(*(m.p[:, m.facets[0]] - m.p[:, m.facets[1]]))
            e6.setdefault(k, []).append((L.mean(), float(r["err"]), int(r["unknowns"])))
    ref = {}
    for r in csv.DictReader(open(E6CSV)):
        ref[6 if r["method"].startswith("SWIMLS + PDE") else 4, int(r["size"])] = float(r["err"])
    say("\n== validate: SWIMLS numba runs of the sweep against the E6 (Python) errors ==")
    for label, rows in results.items():
        if label.startswith("SWIMLS"):
            m = 6 if "m=6" in label else 4
            for r in rows:
                e = ref.get((m, int(r["size"])), np.nan)
                say(f"  m={m} n={int(r['size']):4d}: numba {r['err_nodes']:.15e}  E6 {e:.15e}  "
                    f"diff rel {abs(r['err_nodes'] - e) / e:.1e} abs {abs(r['err_nodes'] - e):.1e}")
    say("\n== validate: NGSolve P2/P3 (uniform h) vs E6 isoparametric P2/P3 at equal mesh size "
        "(h = mean edge length; E6 interpolated log-log) ==")
    for k in (2, 3):
        lbl = [l for l in results if l.startswith(f"NGSolve P{k},")]
        sk = [l for l in results if l.startswith(f"isoparametric P{k}")]
        if not lbl:
            continue
        H = np.array(sorted(e6[k]))
        for r in results[lbl[0]]:
            h = r["h"]
            if not np.isfinite(h) or not (H[0, 0] <= h <= H[-1, 0]):
                say(f"  P{k} level {int(r['size'])}: h {h:.4f} outside E6's range")
                continue
            e = np.exp(np.interp(np.log(h), np.log(H[:, 0]), np.log(H[:, 1])))
            say(f"  P{k} level {int(r['size'])}: h {h:.4f}  NGSolve err nodes {r['err_nodes']:.3e}"
                f" (interior nodes {r['err_nodes_interior']:.3e})  E6 at this h {e:.3e}  ratio "
                f"{r['err_nodes'] / e:.2f} (interior {r['err_nodes_interior'] / e:.2f})  (unknowns "
                f"{int(r['unknowns'])} vs E6 "
                f"{np.exp(np.interp(np.log(h), np.log(H[:, 0]), np.log(H[:, 2]))):.0f})")
        for lev in ((1, 2) if quick else (1, 2, 3, 4)):
            r = _ngsolve(k, lev, 0.5, "sparsecholesky", "refine")
            e = np.exp(np.interp(np.log(r["h"]), np.log(H[:, 0]), np.log(H[:, 1])))
            say(f"  P{k} nested refinement of the maxh 0.5 mesh, level {lev}: h {r['h']:.4f}  "
                f"err nodes {r['err_nodes']:.3e} (interior {r['err_nodes_interior']:.3e})  E6 at "
                f"this h {e:.3e}  ratio {r['err_nodes'] / e:.2f}")
        if sk:
            for r in results[sk[0]]:
                lev = int(r["size"])
                ref = [x for x in csv.DictReader(open(E6FEM)) if f"P{k}" in x["method"]
                       and int(x["size"]) == lev]
                if ref:
                    say(f"  skfem P{k} level {lev} rerun here: err {r['err_nodes']:.6e} vs E6 csv "
                        f"{float(ref[0]['err']):.6e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, < 3 min")
    ap.add_argument("--mem-limit", type=float, default=12.0, help="GB (default 12)")
    ap.add_argument("--inverse", default="sparsecholesky", help="NGSolve direct solver")
    ap.add_argument("--stages", nargs="+", default=["check", "sweep", "validate", "report"])
    a = ap.parse_args()
    sfx = "_quick" if a.quick else ""
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    out = lambda name, ext: res / f"{name}{sfx}{ext}"
    log = open(out("e12_tuned_fem", ".log"), "a")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    t0 = time.time()
    info = machine_info()
    info.update(started=time.strftime("%Y-%m-%d %H:%M:%S %z"), args=vars(a))
    json.dump(info, open(out("e12_machine", ".json"), "w"), indent=1)
    say(f"\n# E12 {'quick' if a.quick else 'full'} run, {info['started']}\n# machine: "
        f"{json.dumps({k: v for k, v in info.items() if k != 'args'})}")
    if "check" in a.stages:
        stage_check(a.quick, out, say)
    P = plan(a.quick, a.inverse)
    results = {}
    if any(s in a.stages for s in ("sweep", "validate", "report")):
        if "sweep" in a.stages:
            say("\n== sweep ==")
        results = run_sequences(P, out("e12_tuned_fem", ".csv"), a.mem_limit, say,
                                not a.quick) \
            if "sweep" in a.stages else {l: [r for (m, s), r in _load(out("e12_tuned_fem", ".csv")).items()
                                             if m == l] for l, *_ in P}
    if "validate" in a.stages:
        validate(results, say, a.quick)
    if "report" in a.stages:
        report(results, a.mem_limit, say)
    say(f"\n# done in {(time.time() - t0) / 60:.1f} min")
    log.close()


if __name__ == "__main__":
    main()
