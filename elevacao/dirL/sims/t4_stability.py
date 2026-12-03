"""(2026-12-02) T4: when M=sym(A) is not PD, is there a substitution K (K>=0, Kp=0) making
tatonnement Jacobian J=-(A+K) unstable (eigenvalue with Re>0)?  p = 1-vector, A = (1/k) sum w h s^T.
Search: K = t * P_{E-perp} for E=span{x,p}, x = negative directions of M; plus random PSD K on p-perp."""
import numpy as np, sys
sys.path.insert(0,'../../sim'); from d2_proto_spread import draw
rng=np.random.default_rng(21)
L=30; found=notfound=0; pd_stable=0
for trial in range(300):
    k=int(rng.uniform(1.0,2.8)*L)
    f,d=draw(k,L); A=(d.T@f)/k          # A_{jl} = mean d_j f_l  (income-effect matrix)
    M=(A+A.T)/2; ev,V=np.linalg.eigh(M)
    p=np.ones(L)/np.sqrt(L)
    if ev[0]>0:
        # PD: check -A stable (should be, sym part negative)
        pd_stable+= np.linalg.eigvals(-A).real.max()<0; continue
    ok=False
    cand=[V[:,j] for j in range(L) if ev[j]<0]
    for x in cand:
        x=x-p*(p@x); 
        if np.linalg.norm(x)<1e-9: continue
        x/=np.linalg.norm(x); Q=np.c_[p,x]; Pe=np.eye(L)-Q@Q.T
        for t in [1e1,1e2,1e3,1e4]:
            if np.linalg.eigvals(-(A+t*Pe)).real.max()>1e-12: ok=True;break
        if ok: break
    if not ok:  # random search
        Pp=np.eye(L)-np.outer(p,p)
        for _ in range(300):
            B=rng.standard_normal((L,L)); K=Pp@B@B.T@Pp*10**rng.uniform(-3,3)
            if np.linalg.eigvals(-(A+K)).real.max()>1e-12: ok=True;break
    found+=ok; notfound+= (not ok)
print(f"M PD cases: {pd_stable} all stable. M not PD: unstable-K found {found}, not found {notfound}")
