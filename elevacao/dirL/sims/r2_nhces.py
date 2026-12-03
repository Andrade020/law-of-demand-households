"""(2026-12-02) R2: actual Law of Demand vs certificate, nonhomothetic CES households (Comin-Lashkari-Mestieri).
s_j = Om_j (p_j/w)^(1-sig) C^(eps_j(1-sig)),  sum_j s_j = 1 defines C.  At p=1:
 dln x_j/dln p_l = (1-sig)[d_jl - eps_j s_l/ebar] - d_jl ;  eta_j = dln x_j/dln w = 1 + (1-sig)(eps_j/ebar - 1).
Aggregate Jacobian J = mean_i diag(x_i) E_i.  Actual LoD: sym(J) neg. def.  Certificate: M = mean_i w_i sym(h_i s_i^T) PD."""
import numpy as np
rng=np.random.default_rng(41)
def households(k,L,sig,tau):
    a=rng.standard_normal((k,L)); eps=np.exp(tau*rng.standard_normal((k,L))); w=np.exp(0.3*rng.standard_normal(k))
    # solve for lnC: sum_j exp(a_j + (1-sig)(-ln w) + eps_j(1-sig) lnC) = 1  (monotone in lnC if sig<1; handle sig>1 too)
    lnC=np.zeros(k)
    for _ in range(100):
        z=a+(1-sig)*(-np.log(w))[:,None]+(1-sig)*eps*lnC[:,None]
        e=np.exp(z-0); g=e.sum(1)-1; dg=((1-sig)*eps*e).sum(1)
        lnC-= g/dg
    s=np.exp(a+(1-sig)*(-np.log(w))[:,None]+(1-sig)*eps*lnC[:,None]); s/=s.sum(1,keepdims=True)
    return s,eps,w
def stats(k,L,sig,tau):
    s,eps,w=households(k,L,sig,tau)
    ebar=(s*eps).sum(1)
    eta=1+(1-sig)*(eps/ebar[:,None]-1)
    x=s*w[:,None]
    # J = mean_i diag(x_i) [ (1-sig)(I - eps s^T/ebar) - I ]
    J=np.diag(x.mean(0))*(-sig)  # diag part: (1-sig-1) = -sig
    J-= (1-sig)*np.einsum('ij,il->jl',x*eps/ebar[:,None],s)/k
    lod=np.linalg.eigvalsh((J+J.T)/2)[-1]<0
    h=s*eta; M=np.einsum('i,ij,il->jl',w,h,s)/k; M=(M+M.T)/2
    cert=np.linalg.eigvalsh(M)[0]>0
    return lod,cert
if __name__=="__main__":
 L=30; tau=0.6
 for sig in [0.0,0.1,0.3,0.6,0.9,1.5]:
     row=[]
     for c in [0.25,0.5,1.0,1.5,2.0,3.0,4.0,6.0]:
         k=max(1,int(c*L)); n=80; r=np.array([stats(k,L,sig,tau) for _ in range(n)])
         row.append(f"{c}:{r[:,0].mean():.2f}/{r[:,1].mean():.2f}")
     print(f"sigma={sig}: k/L: P(actual LoD)/P(certificate)  ", " ".join(row), flush=True)
