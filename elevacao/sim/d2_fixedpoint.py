"""(2026-12-02) Deterministic-equivalent threshold for M = (1/k) sum_i Y_i J Y_i^T, rows Y_ij ~ N(0,C_j),
C_j=[[1,rho_j],[rho_j,1]], J=[[0,.5],[.5,0]]. Fixed point at z=0-:
 g_j = 1/(-z + tr(C_j J (I+Omega J)^{-1})),  Omega = (1/k) sum_j g_j C_j  (gamma = L/k).
c* = smallest k/L for which a positive solution exists."""
import numpy as np
J=np.array([[0,.5],[.5,0]])
def solvable(rhos,c,z=-1e-10,it=20000):
    L=len(rhos); k=c*L
    Cs=np.array([[[1,r],[r,1]] for r in rhos])
    g=np.full(L,1.0)
    for t in range(it):
        Om=(g[:,None,None]*Cs).sum(0)/k
        Minv=np.linalg.inv(np.eye(2)+Om@J)
        den=-z+np.einsum('jab,bc,ca->j',Cs,J,Minv)
        if np.any(den<=0) or not np.all(np.isfinite(den)): return False
        gn=1/den
        if np.max(np.abs(gn-g))<1e-12*np.max(gn): return True
        g=0.5*g+0.5*gn
        if g.max()>1e12: return False
    return np.max(np.abs(gn-g))<1e-8*np.max(gn)
def cstar(rhos,lo=1.0,hi=200.0):
    for _ in range(60):
        mid=(lo+hi)/2
        if solvable(rhos,mid): hi=mid
        else: lo=mid
    return hi
for r in [0.95,0.8,0.6]:
    print(f"rho={r}: fixed-point c*={cstar(np.full(50,r)):.4f}  closed form={1/(1-np.sqrt(1-r*r)):.4f}",flush=True)
print("mixture 0.9/0.5: fixed-point c*=%.4f (simulation ~4.8)"%cstar(np.r_[np.full(50,0.9),np.full(50,0.5)]))
