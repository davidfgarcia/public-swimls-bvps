"""E30 - Shepard-Taylor collocation baseline in 2-D, the paper's square setting.

With the weight of the paper's 2-D experiments (Q-E6 in numerics/, "compact"): the
tensor-product bump |t|^-alpha prod_d exp(1 - 1/(1 - (t_d/delta)^2)), delta = c h, swept over
c in {1.25, 1.75, 2.25, 3}.  SWIMLS numbers for the same setting (tensor bump 1.75h, m = 4 and
2.25h, m = 6, boundary rule, sparse solver): numerics/results/e6_error_vs_work_2d_compact.log.
The boundary rule of SWIMLS enlarges the support where the local least-squares fit is poor; the
Shepard-Taylor blend has no local fit and is defined wherever one node is in the support, so no
rule is used here.

Problem: Delta u = f on [0,1]^2, with u = sin(2x+1) cosh y, the nodes of the SWIMLS runs, 2x2 Gauss points
per cell, Dirichlet rows at Gauss points of the boundary segments, boundary unknowns u and the
tangential derivative fixed as in swimls_bvp/poisson2d.py, the singular weight above
normalized to a partition of unity.
Reconstruction sum_j wbar_j(x) T_j(x).  Variants:
  {u, u_x, u_y}            alpha = 2   (SWIMLS Hermite's unknowns)
  {u, u_x, u_y, Delta u}   alpha = 4   (SWIMLS embedded's data; T_j gets (f(x_j)/4)|t|^2)
  full 4-jet as unknowns   alpha = 6   (15 per node, 6x6 Gauss points per cell and 6 per
                                         boundary segment; with 4x4 the errors grow)
Unknowns scaled by h^|e|; columns equilibrated; dense lstsq below 4000 unknowns, otherwise
sparse normal equations with one refinement step.

Writes results/e30_shepard_taylor_2d_final.log.  Run:  python3 -m experiments.e30_shepard_taylor_2d_final  (~20 min)
"""
import time
from math import factorial
from pathlib import Path

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl

ROOT = Path(__file__).resolve().parents[1]
U=lambda x,y:(np.sin(2*x+1)*np.cosh(y),2*np.cos(2*x+1)*np.cosh(y),np.sin(2*x+1)*np.sinh(y))
F=lambda x,y:-3*np.sin(2*x+1)*np.cosh(y)

def wbar(P, nodes, alpha, delta):
    """Normalized tensor-bump singular weights at P: values, gradients, Laplacians."""
    T = P - nodes
    act = np.nonzero((np.abs(T) < delta).all(1))[0]
    t = T[act]
    sd = t / delta
    r2 = (t ** 2).sum(1)
    lw = -alpha / 2 * np.log(r2) + (1 - 1 / (1 - sd ** 2)).sum(1)
    lw -= lw.max()
    W = np.exp(lw)
    g = -alpha * t / r2[:, None] - 2 * sd / (delta * (1 - sd ** 2) ** 2)      # grad log W
    lap_lw = (-(2 / delta ** 2) * (1 + 3 * sd ** 2) / (1 - sd ** 2) ** 3).sum(1)  # log r harmonic in 2-D
    G = W[:, None] * g
    LW = W * (lap_lw + (g ** 2).sum(1))
    S = W.sum(); GS = G.sum(0); LS = LW.sum()
    w = W / S; gw = (G - w[:, None] * GS) / S; lwbar = (LW - 2 * (gw @ GS) - w * LS) / S
    return act, w, gw, lwbar


def monos(k):
    return [(a,b) for e in range(k+1) for a in range(e,-1,-1) for b in [e-a]]

def solve(n,variant,alpha,c,k=1,ngauss=2,nbd=2):
    t=np.linspace(0,1,n); h=t[1]-t[0]; X,Y=np.meshgrid(t,t,indexing='ij'); nodes=np.c_[X.ravel(),Y.ravel()]
    N=len(nodes); delta=c*h
    if variant=='full': ms=monos(k)
    else: ms=monos(1)                             # u, ux, uy
    nu=len(ms)
    def basis(tt,ms_):                            # value, grad, laplacian of (s^a/a!)(r^b/b!) with s=(dx/h)
        out=[]
        for a,b in ms_:
            sx,sy=tt[:,0]/h,tt[:,1]/h
            v=sx**a/factorial(a)*sy**b/factorial(b)
            gx=(sx**(a-1)/factorial(a-1) if a else 0*sx)*sy**b/factorial(b)/h
            gy=sx**a/factorial(a)*(sy**(b-1)/factorial(b-1) if b else 0*sy)/h
            lx=(sx**(a-2)/factorial(a-2) if a>1 else 0*sx)*sy**b/factorial(b)/h**2
            ly=sx**a/factorial(a)*(sy**(b-2)/factorial(b-2) if b>1 else 0*sy)/h**2
            out.append((v,gx,gy,lx+ly))
        return out
    rows=[];cols=[];vals=[];rhs=[]; r=0
    g=np.polynomial.legendre.leggauss(ngauss)[0]; s=(g+1)/2
    def add_row(P,kind,wt):
        nonlocal r
        act,w,gw,lw=wbar(P[None],nodes,alpha,delta)
        tt=P[None]-nodes[act]; B=basis(tt,ms); extra=0.0
        for q,(v,gx,gy,lp) in enumerate(B):
            if kind=='lap': val=lw*v+2*(gw[:,0]*gx+gw[:,1]*gy)+w*lp
            else: val=w*v
            rows.extend([r]*len(act)); cols.extend(nu*act+q); vals.extend(wt*val)
        if variant=='embedded':                    # + (f(x_j)/4)|t|^2 term, known
            q2=(tt**2).sum(1)/4; fj=F(nodes[act,0],nodes[act,1])
            if kind=='lap': extra=(lw*q2+2*(gw*tt/2).sum(1)+w*1.0)@fj
            else: extra=(w*q2)@fj
        return extra
    for i in range(n-1):
        for j in range(n-1):
            for a in s:
                for b in s:
                    P=np.array([t[i]+a*h,t[j]+b*h]); ex=add_row(P,'lap',h*h); rhs.append(h*h*(F(*P)-ex)); r+=1
    sb=(np.polynomial.legendre.leggauss(nbd)[0]+1)/2
    for i in range(n-1):
        for a in sb:
            for P in ((t[i]+a*h,0.0),(t[i]+a*h,1.0),(0.0,t[i]+a*h),(1.0,t[i]+a*h)):
                P=np.array(P); ex=add_row(P,'val',1.0); rhs.append(U(*P)[0]-ex); r+=1
    A=sps.csr_matrix((vals,(rows,cols)),shape=(r,nu*N)); rhs=np.array(rhs)
    # fixed boundary unknowns as in swimls_bvp/poisson2d.py (u and tangential derivative), scaled by h for derivs
    fixed={}
    for kk,(x,y) in enumerate(nodes):
        ox,oy=x in(0.0,1.0),y in(0.0,1.0)
        if ox or oy:
            gu,gx,gy=U(x,y); fixed[nu*kk]=gu
            if oy: fixed[nu*kk+ms.index((1,0))]=gx*h
            if ox: fixed[nu*kk+ms.index((0,1))]=gy*h
    fi=np.array(sorted(fixed)); fv=np.array([fixed[i] for i in fi])
    free=np.setdiff1d(np.arange(nu*N),fi)
    rhs=rhs-A[:,fi]@fv; Af=A[:,free].tocsc()
    d=1/np.sqrt(np.asarray(Af.multiply(Af).sum(0)).ravel()+1e-300); Ds=sps.diags(d)
    As=(Af@Ds)
    if As.shape[1]<4000:
        z=np.linalg.lstsq(As.toarray(),rhs,rcond=None)[0]
    else:
        AtA=(As.T@As).tocsc(); z=spl.spsolve(AtA,As.T@rhs)
        z+=spl.spsolve(AtA,As.T@(rhs-As@z))          # one step of refinement
    Z=np.zeros(nu*N); Z[fi]=fv; Z[free]=d*z
    err=np.max(np.abs(Z[0::nu]-U(nodes[:,0],nodes[:,1])[0]))
    return err,len(free)



def main():
    log = open(ROOT / "results" / "e30_shepard_taylor_2d_final.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")

    runs = [("hermite", 2, 1, 2, (1.25, 1.75, 2.25, 3.0), (5, 9, 17, 33)),
            ("embedded", 4, 1, 2, (1.25, 1.75, 2.25, 3.0), (5, 9, 17, 33)),
            ("full", 6, 4, 6, (1.25, 1.75, 2.25), (5, 9, 17)),
            ("full", 6, 4, 6, (1.75,), (33,))]
    for variant, alpha, k, ng, cs, ns in runs:
        for c in cs:
            e = []
            for n in ns:
                t0 = time.time()
                er, nf = solve(n, variant, alpha, c, k, ng, ng)
                e.append(er)
                say(f"{variant:8s} k={k} alpha={alpha} gauss={ng}x{ng} c={c:4.2f} n={n:3d} "
                    f"unknowns={nf:6d} nodal err {er:.2e} ({time.time() - t0:.0f} s)")
            if len(e) > 1:
                say("    orders: " + " ".join(f"{np.log2(e[i] / e[i + 1]):.2f}" for i in range(len(e) - 1)))
    log.close()


if __name__ == "__main__":
    main()
