"""Sparse 2-D baselines for the error-versus-work comparison (E6).

- `fd9_square`: the compact 9-point (Mehrstellen) scheme for -Delta u = -f on [0, 1]^2,
  O(h^4), with the right-hand side (8 f_ij + f_N + f_S + f_E + f_W) / 12 (f values only, no
  analytic Laplacian of f).
- `fem_disk`: isoparametric Lagrange P_k finite elements (k = 2, 3) on the unit disk.  The
  straight-sided mesh is `skfem.MeshTri1.init_circle`; cells with a boundary edge are curved
  by the blending s^2 (arc(r) - chord(r)), s = l_a + l_b, r = l_b / s, whose leading part is
  quadratic in the barycentrics (Zlamal's s (arc - chord) is rational and costs P3 an order),
  and the P_k nodes are placed with that map
  (Lenoir), so the geometry has degree k and the L^2 error keeps order k + 1.

Both solve with CHOLMOD when scikit-sparse is installed (SuperLU otherwise) and return the
assembly and solve times separately.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _spd_solve(K, b):
    """Solution and the number of nonzeros of the factor (Cholesky, or LU without CHOLMOD)."""
    try:
        from sksparse.cholmod import cho_factor
    except ImportError:
        lu = spla.splu(K.tocsc())
        return lu.solve(b), lu.L.nnz + lu.U.nnz
    F = cho_factor(K.tocsc(), lower=True, order="best")
    nnz = F.nnz
    return F.solve(b), int(nnz() if callable(nnz) else nnz)


@dataclass
class Baseline:
    points: np.ndarray            # where the unknowns live (grid nodes / FE nodes)
    values: np.ndarray
    unknowns: int
    nnz: int                      # of the system matrix
    times: dict = field(default_factory=dict)
    factor_nnz: int = 0


# --------------------------------------------------------------------------- square
def fd9_square(f, g, n):
    t0 = time.perf_counter()
    t = np.linspace(0.0, 1.0, n)
    h = t[1] - t[0]
    X, Y = np.meshgrid(t, t, indexing="ij")
    F = f(X, Y)
    G = g(X, Y)[0]
    m = n - 2
    idx = -np.ones((n, n), dtype=np.int64)
    idx[1:-1, 1:-1] = np.arange(m * m).reshape(m, m)
    st = {(0, 0): 20.0, (1, 0): -4.0, (-1, 0): -4.0, (0, 1): -4.0, (0, -1): -4.0,
          (1, 1): -1.0, (1, -1): -1.0, (-1, 1): -1.0, (-1, -1): -1.0}   # -6 h^2 Delta_h
    I, J = np.meshgrid(np.arange(1, n - 1), np.arange(1, n - 1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    row = idx[I, J]
    rhs = -(h * h / 2.0) * (8 * F[I, J] + F[I + 1, J] + F[I - 1, J] + F[I, J + 1] + F[I, J - 1])
    rr, cc, vv = [], [], []
    for (di, dj), c in st.items():
        col = idx[I + di, J + dj]
        inside = col >= 0
        rr.append(row[inside]), cc.append(col[inside]), vv.append(np.full(inside.sum(), c))
        rhs[~inside] -= c * G[I + di, J + dj][~inside]
    K = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                      shape=(m * m, m * m))
    t1 = time.perf_counter()
    u, fnnz = _spd_solve(K, rhs)
    t2 = time.perf_counter()
    U = G.copy()
    U[1:-1, 1:-1] = u.reshape(m, m)
    return Baseline(np.c_[X.ravel(), Y.ravel()], U.ravel(), m * m, K.nnz,
                    {"assembly": t1 - t0, "solve": t2 - t1}, fnnz)


# --------------------------------------------------------------------------- disk
def _ref_nodes(k):
    """Lagrange P_k nodes on the reference triangle, as barycentric (l0, l1, l2), ordered
    vertices, then edges (0-1, 1-2, 2-0, each from its first vertex), then interior."""
    V = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    E = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for s in range(1, k):
            l = [0, 0, 0]
            l[a], l[b] = (k - s) / k, s / k
            E.append(tuple(l))
    In = [(i / k, j / k, (k - i - j) / k) for i in range(1, k) for j in range(1, k)
          if k - i - j >= 1]
    return np.array(V + E + In, dtype=float)


def _monomials(k, xi, eta):
    return np.stack([xi ** a * eta ** b for a in range(k + 1) for b in range(k + 1 - a)], -1)


def _monomial_grads(k, xi, eta):
    dx, dy = [], []
    for a in range(k + 1):
        for b in range(k + 1 - a):
            dx.append(a * xi ** max(a - 1, 0) * eta ** b if a else 0 * xi)
            dy.append(b * xi ** a * eta ** max(b - 1, 0) if b else 0 * xi)
    return np.stack(dx, -1), np.stack(dy, -1)


def _tri_quadrature(order):
    from skfem.quadrature import get_quadrature
    from skfem.refdom import RefTri
    X, W = get_quadrature(RefTri, order)
    return X[0], X[1], W


def _curved_mesh(k, nrefs):
    """Mesh of the unit disk (skfem MeshTri1.init_circle) with P_k node positions placed by the
    s^2 arc blend on boundary cells: (X node positions, cell_dofs, on-boundary mask, ref nodes)."""
    from skfem import MeshTri1
    mesh = MeshTri1.init_circle(nrefs)
    P, T = mesh.p.T.copy(), mesh.t.T.copy()
    P[mesh.boundary_nodes()] /= np.hypot(*P[mesh.boundary_nodes()].T)[:, None]
    ref = _ref_nodes(k)
    nl = len(ref)
    # global numbering: vertices, then k-1 nodes per edge, then interior nodes per cell
    edges = {}
    ndof = len(P)
    cell_dofs = np.zeros((len(T), nl), dtype=np.int64)
    cell_dofs[:, :3] = T
    for c, tri in enumerate(T):
        pos = 3
        for a, b in ((0, 1), (1, 2), (2, 0)):
            va, vb = tri[a], tri[b]
            key = (min(va, vb), max(va, vb))
            if key not in edges:
                edges[key] = np.arange(ndof, ndof + k - 1)
                ndof += k - 1
            d = edges[key] if va < vb else edges[key][::-1]
            cell_dofs[c, pos:pos + k - 1] = d
            pos += k - 1
        ni = nl - pos
        cell_dofs[c, pos:] = np.arange(ndof, ndof + ni)
        ndof += ni
    bset = set(mesh.boundary_nodes().tolist())
    bedges = {tuple(sorted(e)) for e in mesh.facets[:, mesh.boundary_facets()].T.tolist()}
    # node positions through the blended map (curved cells) or the affine one
    X = np.zeros((ndof, 2))
    onb = np.zeros(ndof, dtype=bool)
    for c, tri in enumerate(T):
        v = P[tri]
        x = ref @ v
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (min(tri[a], tri[b]), max(tri[a], tri[b])) in bedges:   # boundary edge: blend the arc
                la, lb = ref[:, a], ref[:, b]
                s = la + lb
                ok = s > 1e-14
                th_a, th_b = np.arctan2(v[a, 1], v[a, 0]), np.arctan2(v[b, 1], v[b, 0])
                dth = (th_b - th_a + np.pi) % (2 * np.pi) - np.pi
                r = np.where(ok, lb / np.where(ok, s, 1.0), 0.0)
                arc = np.c_[np.cos(th_a + r * dth), np.sin(th_a + r * dth)]
                chord = (1 - r)[:, None] * v[a] + r[:, None] * v[b]
                x += np.where(ok[:, None], (s * s)[:, None] * (arc - chord), 0.0)
                on_edge = np.isclose(s, 1.0)
                onb[cell_dofs[c, on_edge]] = True
        X[cell_dofs[c]] = x
    onb[list(bset)] = True
    return X, cell_dofs, onb, ref


def disk_quadrature(nrefs, order, k=3, rotate=0.1234):
    """Quadrature points and weights on the unit disk over the curved P_k mesh of
    `_curved_mesh` (exact up to the O(h^{k+1}) geometry): (points (nq, 2), weights (nq,)).
    The mesh is rotated by `rotate` radians, so that no quadrature point (e.g. a centroid)
    lands on a grid node of a collocation method sharing the disk."""
    X, cell_dofs, _, ref = _curved_mesh(k, nrefs)
    Cinv = np.linalg.inv(_monomials(k, ref[:, 1], ref[:, 2]))
    qx, qy, qw = _tri_quadrature(order)
    Phi = _monomials(k, qx, qy) @ Cinv
    Dx, Dy = _monomial_grads(k, qx, qy)
    dPhi = np.stack([Dx @ Cinv, Dy @ Cinv])
    Xc = X[cell_dofs]
    J = np.einsum("dql,cle->cqed", dPhi, Xc)
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    xq = np.einsum("ql,cle->cqe", Phi, Xc)
    c, sn = np.cos(rotate), np.sin(rotate)
    xq = xq.reshape(-1, 2) @ np.array([[c, sn], [-sn, c]])
    return xq, (np.abs(det) * qw[None, :]).ravel()


def fem_disk(f, g, k, nrefs):
    """Isoparametric P_k FEM for Delta u = f on the unit disk, u = g on the circle."""
    t0 = time.perf_counter()
    X, cell_dofs, onb, ref = _curved_mesh(k, nrefs)
    nl = len(ref)
    ndof = len(X)
    # reference basis: Lagrange P_k via the monomial Vandermonde at the reference nodes
    xi_n, eta_n = ref[:, 1], ref[:, 2]
    Cinv = np.linalg.inv(_monomials(k, xi_n, eta_n))         # phi = monomials @ Cinv
    qx, qy, qw = _tri_quadrature(2 * k + 2)
    Phi = _monomials(k, qx, qy) @ Cinv                       # (nq, nl)
    Dx, Dy = _monomial_grads(k, qx, qy)
    dPhi = np.stack([Dx @ Cinv, Dy @ Cinv])                  # (2, nq, nl)
    Xc = X[cell_dofs]                                        # (nc, nl, 2)
    J = np.einsum("dql,cle->cqed", dPhi, Xc)                 # dx_e / dxi_d
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    Jinv = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1),
                     np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / det[..., None, None]
    G = np.einsum("cqkd,kql->cqdl", Jinv, dPhi)              # physical gradients
    wq = np.abs(det) * qw[None, :]
    Ke = np.einsum("cq,cqdl,cqdm->clm", wq, G, G)
    xq = np.einsum("ql,cle->cqe", Phi, Xc)
    fe = -np.einsum("cq,cq,ql->cl", wq, f(xq[..., 0], xq[..., 1]), Phi)   # -Delta u = -f
    rows = np.repeat(cell_dofs, nl, axis=1).ravel()
    cols = np.tile(cell_dofs, (1, nl)).ravel()
    K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof))
    b = np.bincount(cell_dofs.ravel(), fe.ravel(), minlength=ndof)
    u = np.zeros(ndof)
    u[onb] = g(X[onb, 0], X[onb, 1])[0]
    free = ~onb
    Kff = K[free][:, free]
    rhs = b[free] - K[free][:, onb] @ u[onb]
    t1 = time.perf_counter()
    u[free], fnnz = _spd_solve(Kff, rhs)
    t2 = time.perf_counter()
    out = Baseline(X, u, int(free.sum()), Kff.nnz, {"assembly": t1 - t0, "solve": t2 - t1},
                   fnnz)
    out.cells, out.Phi, out.wq = cell_dofs, Phi, wq
    return out
