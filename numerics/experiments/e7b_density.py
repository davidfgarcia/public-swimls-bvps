"""Why the strong form with 2.25h + the boundary rule is dense on the disk (Q-E7b).

Reruns the strong-form disk solver with the Q-E7b settings (embedded, m = 6, tensor bump, 2.25h + rule) at
n = 17, 25, 33. It records every quadrature point's support and the nodes it sees, and reports:
  - how many points the boundary rule enlarges, and how far;
  - where they lie (distance to the nearest node), and why the rule fires there (initial rows, rank, cond);
  - for each trigger separately: where the points lie, how far they grow and how many nodes they see;
  - the node graph (nodes i, j are coupled when some quadrature point sees both), exactly: stored entries and
    mean per node with all points, without the points enlarged only by the conditioning test, and without any
    enlarged point; and the node pairs that the boundary-triggered (too few rows) points add, listed.
Usage: python3 -m experiments.e7b_density [n ...]; writes results/e7b_density.log (about 3 min)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

import quadrature_bvps  # noqa: F401  (puts swimls_bvp on the path)
import quadrature_bvps.strong2d as strong2d
from experiments.e7b_strong_galerkin_disk import F, U
from quadrature_bvps.rows2d import RowEval2D
from swimls_bvp.poisson2d import disk_nodes

C_DELTA = 2.25
LOG = Path(__file__).resolve().parents[1] / "results" / "e7b_density.log"


class Recorder(RowEval2D):
    """Row evaluator that keeps each point's support (stats) and the data rows it uses."""
    last = None

    def __init__(self, op, stats, weight, adapt):
        super().__init__(op, [], weight, adapt)
        self.keeps = []
        Recorder.last = self

    def rows(self, x, want=("u", "lap")):
        keep, R = super().rows(x, want)
        self.keeps.append(np.asarray(keep))
        return keep, R


def node_graph(P):
    """Node graph: nodes i, j are coupled when some quadrature point (row of P) sees both; diagonal included."""
    G = (P.T @ P).tocsr()
    G.data[:] = 1.0
    return G

def run(n, out):
    strong2d.RowEval2D = Recorder
    s = strong2d.solve_disk_strong(F, U, n, "embedded", 6, c_delta=C_DELTA, cutoff=1e-16,
                                   weight="bump-tensor", adapt={}, order=7)
    ev = Recorder.last
    nodes, isb, h = disk_nodes(n)
    N = len(nodes)
    st = np.array(ev.stats)                                   # x, y, cond G, local rows, delta_x, delta_y
    half = np.maximum(st[:, 4], st[:, 5]) / h                 # support half-width / h
    grown = half > C_DELTA + 1e-9
    K = np.array([len(k) for k in ev.keeps]) // 4             # data rows per node: u, dx, dy, lap
    dist, near = cKDTree(nodes).query(st[:, :2])
    dist /= h
    out(f"n = {n}: unknowns {s.shape[1]}, nnz/row {s.nnz / s.shape[0]:.0f}, nodes {N}, h = {h:.4f}, "
        f"quadrature points {len(st)}")
    out(f"  support half-width / h: median {np.median(half):.2f}, max {half.max():.2f}; enlarged at "
        f"{grown.sum()} points ({grown.mean():.1%}), at the cap at {np.mean(half >= 4 * C_DELTA * 0.999):.1%}")
    out(f"  nodes seen by a point: median {np.median(K):.0f}, max {K.max()} ({K.max() / N:.0%} of the nodes)")
    out(f"  distance to the nearest node / h: all points median {np.median(dist):.3f}; enlarged points median "
        f"{np.median(dist[grown]):.3f}, max {dist[grown].max():.3f}; nearest node on the boundary for "
        f"{np.sum(isb[near[grown]])}, interior for {np.sum(~isb[near[grown]])}")
    trigger = np.full(len(st), "", dtype=object)            # why the rule fires at each enlarged point
    for q in np.nonzero(grown)[0]:
        x = st[q, :2]
        t = x[None, :] - nodes
        fit, err = ev._fit(x, t, np.sum(t * t, axis=1), np.array([C_DELTA * h] * 2), True)
        if err is not None:
            trigger[q] = "rank"
        elif fit["Rk"] < ev.adapt["rows"] * fit["M"]:
            trigger[q] = "rows"
        else:
            trigger[q] = "cond"
    out(f"  why the rule fires at the enlarged points (initial support): too few rows {np.sum(trigger == 'rows')}, "
        f"rank deficient {np.sum(trigger == 'rank')}, cond G > {ev.adapt['cond']:.0e} only {np.sum(trigger == 'cond')}")
    radius = np.hypot(st[:, 0], st[:, 1])
    for name, label in (("cond", "cond G only"), ("rows", "too few rows"), ("rank", "rank deficient")):
        m = trigger == name
        if m.any():
            out(f"    {label:14s}: {m.sum():4d} points, radius median {np.median(radius[m]):.3f}, distance to node / h "
                f"median {np.median(dist[m]):.3f}, half-width / h median {np.median(half[m]):.2f} max {half[m].max():.2f}, "
                f"nodes seen median {np.median(K[m]):.0f} max {K[m].max()}")
    rows = np.concatenate([np.full(len(k), q) for q, k in enumerate(ev.keeps)])
    P = sp.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(ev.keeps) // 4)), shape=(len(st), N))
    P.data[:] = 1.0
    cond = trigger == "cond"
    graphs = {"all points": node_graph(P), "without the cond-only points": node_graph(P[~cond]),
              "without any enlarged point": node_graph(P[~grown])}
    for name, G in graphs.items():
        out(f"  node graph, {name:28s}: {G.nnz:8d} stored entries (diagonal included), mean {G.nnz / N:7.2f} "
            f"per node ({G.nnz / N / N:.0%} of the nodes)")
    extra = (graphs["without the cond-only points"] - graphs["without any enlarged point"]).tocoo()
    pairs = sorted({(int(i), int(j)) for i, j, v in zip(extra.row, extra.col, extra.data) if v > 0 and i < j})
    out(f"  node pairs added by the too-few-rows points (unordered, zero-based node indices): {len(pairs)}"
        + (f": {pairs}" if pairs else ""))

def main():
    ns = [int(a) for a in sys.argv[1:]] or [17, 25, 33]
    lines = []

    def out(line):
        print(line, flush=True)
        lines.append(line)

    for n in ns:
        run(n, out)
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
