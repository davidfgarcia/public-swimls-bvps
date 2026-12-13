"""E28 - Shepard-Taylor collocation baseline in 1-D.

Replaces the SWIMLS reconstruction by the Shepard-Taylor blend sum_j wbar_j(x) T_j(x)
(Farwig 1986), with the same bump-damped singular weight |t|^-alpha exp(1-1/(1-(t/delta)^2))
normalized to a partition of unity, the same nodes, Gauss collocation points and boundary rows
(bvp._solve).  Variants: jets {y, y'} (alpha = 2, the Hermite unknowns), {y, y', y''} with y''
from the ODE (alpha = 4, the embedded unknowns), and the full 4-jet as unknowns (5 per node,
alpha = 6, 6 points per interval, least squares, scaled unknowns h^e y^(e)).  For Shepard-Taylor
the support c is swept and the best value reported.  Robin problem, maximum nodal error.

Writes results/e28_shepard_taylor_1d.log.  Run:  python3 -m experiments.e28_shepard_taylor_1d
"""
import warnings
from math import factorial
from pathlib import Path

import numpy as np

from swimls_bvp.bvp import _solve, collocation_points, solve_swimls
from swimls_bvp.problems import problem_robin


def wbar(x, nodes, alpha, delta):
    t=x-nodes; s=t/delta; on=np.abs(s)<1
    W=np.zeros_like(t); W1=np.zeros_like(t); W2=np.zeros_like(t)
    tt=t[on]; ss=s[on]
    W[on]=np.abs(tt)**(-alpha)*np.exp(1-1/(1-ss**2))
    g1=-alpha/tt-2*ss/(delta*(1-ss**2)**2)
    g2=alpha/tt**2-(2/delta**2)*(1+3*ss**2)/(1-ss**2)**3
    W1[on]=W[on]*g1; W2[on]=W[on]*(g2+g1**2)
    S,S1,S2=W.sum(),W1.sum(),W2.sum()
    w=W/S; w1=(W1-w*S1)/S; w2=(W2-2*w1*S1-w*S2)/S
    return w,w1,w2

def solve_st(prob, nodes, jet, alpha, c, embedded=False, per_interval=2):
    """jet = highest derivative carried as data at each node.
    embedded: y'' is defined by the ODE (unknowns y, y'); otherwise all jet orders are unknowns."""
    n=len(nodes); h=np.max(np.diff(nodes)); delta=c*h
    nu = 2 if embedded else jet+1                     # unknowns per node
    xs=collocation_points(nodes, per_interval, "gauss")
    L=np.zeros((len(xs),nu*n)); rhs=np.array([prob.f(x) for x in xs])
    for k,x in enumerate(xs):
        w,w1,w2=wbar(x,nodes,alpha,delta); act=np.nonzero(w)[0]
        P,Q,R=prob.p(x),prob.q(x),prob.r(x)
        for j in act:
            t=x-nodes[j]
            for e in range(jet+1):                     # T_j = sum_e d_{j,e} t^e/e!
                b0=t**e/factorial(e); b1=t**(e-1)/factorial(e-1) if e>=1 else 0.0; b2=t**(e-2)/factorial(e-2) if e>=2 else 0.0
                v0=w[j]*b0; v1=w1[j]*b0+w[j]*b1; v2=w2[j]*b0+2*w1[j]*b1+w[j]*b2
                coef=P*v2+Q*v1+R*v0                    # L applied to w_j * t^e/e!
                if embedded and e==2:                  # d_{j,2} = (f - q y' - r y)/p at x_j
                    pj,qj,rj,fj=prob.p(nodes[j]),prob.q(nodes[j]),prob.r(nodes[j]),prob.f(nodes[j])
                    L[k,nu*j]+=-coef*rj/pj; L[k,nu*j+1]+=-coef*qj/pj; rhs[k]-=coef*fj/pj
                else:
                    L[k,nu*j+e]+=coef
    a1,b1,g1=prob.bc_a; a2,b2,g2=prob.bc_b
    C=np.zeros((2,nu*n)); C[0,0],C[0,1]=a1,b1; C[1,nu*(n-1)],C[1,nu*(n-1)+1]=a2,b2
    z=_solve(L,rhs,C,np.array([g1,g2]))
    return z[0::nu]

prob=problem_robin()
def nodal_err(y,nodes): return np.max(np.abs(y-np.array([prob.exact(x)[0] for x in nodes])))
def solve_st_scaled(prob,nodes,jet,alpha,c,per_interval):
    """Full-jet Shepard-Taylor with scaled unknowns h^e y^(e) (removes the column-scaling floor)."""
    n=len(nodes); h=np.max(np.diff(nodes)); delta=c*h; nu=jet+1
    xs=collocation_points(nodes,per_interval,"gauss")
    L=np.zeros((len(xs),nu*n)); rhs=np.array([prob.f(x) for x in xs])*h*h
    for k,x in enumerate(xs):
        w,w1,w2=wbar(x,nodes,alpha,delta); P,Q,R=prob.p(x),prob.q(x),prob.r(x)
        for j in np.nonzero(w)[0]:
            s=(x-nodes[j])/h
            for e in range(nu):
                b0=s**e/factorial(e); b1=(s**(e-1)/factorial(e-1) if e else 0)/h; b2=(s**(e-2)/factorial(e-2) if e>1 else 0)/h**2
                v0=w[j]*b0; v1=w1[j]*b0+w[j]*b1; v2=w2[j]*b0+2*w1[j]*b1+w[j]*b2
                L[k,nu*j+e]=(P*v2+Q*v1+R*v0)*h*h
    a1,b1,g1=prob.bc_a; a2,b2,g2=prob.bc_b
    C=np.zeros((2,nu*n)); C[0,0],C[0,1]=a1,b1/h; C[1,nu*(n-1)],C[1,nu*(n-1)+1]=a2,b2/h
    z=_solve(L,rhs,C,np.array([g1,g2])); return z[0::nu]

ROOT = Path(__file__).resolve().parents[1]


def main():
    warnings.filterwarnings("ignore")
    log = open(ROOT / "results" / "e28_shepard_taylor_1d.log", "w")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")

    ns = [11, 21, 41, 81, 161]

    def run(label, f, dofs):
        e = []
        for n in ns:
            nodes = np.linspace(0, 1, n)
            e.append(nodal_err(f(nodes), nodes))
        r = [np.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
        say(f"{label:46s} u/node={dofs}  err: " + " ".join(f"{v:8.1e}" for v in e)
            + "   orders: " + " ".join(f"{v:5.2f}" for v in r))

    say("n = " + ", ".join(map(str, ns)) + "; maximum nodal error, Robin problem")
    for m in (4, 6):
        run(f"SWIMLS hermite m={m} (alpha=2)", lambda nd, m=m: solve_swimls(prob, nd, "hermite", m, 2).y, 2)
        run(f"SWIMLS embedded m={m} (alpha=4)", lambda nd, m=m: solve_swimls(prob, nd, "embedded", m, 4).y, 2)
    for c in (1.0, 1.5, 2.0, 3.0):
        run(f"Shepard-Taylor {{y,y'}} alpha=2 c={c}", lambda nd, c=c: solve_st(prob, nd, 1, 2, c), 2)
    for c in (1.0, 1.5, 2.0, 3.0):
        run(f"Shepard-Taylor embedded alpha=4 c={c}", lambda nd, c=c: solve_st(prob, nd, 2, 4, c, embedded=True), 2)
    for c in (1.0, 1.5, 2.0):
        run(f"Shepard-Taylor full 4-jet alpha=6 c={c}", lambda nd, c=c: solve_st_scaled(prob, nd, 4, 6, c, 6), 5)
    log.close()


if __name__ == "__main__":
    main()
