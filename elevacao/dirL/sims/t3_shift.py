"""(2026-12-02) Phase boundary with substitution, isotropic separable model:
actual LoD <=> lambda_min(aW1 - bW2 + s I) > 0, a=(1+rho)/2, b=(1-rho)/2. Left edge e(gamma) = max_{m} K(-m),
K(g)=1/g + a/(1-gamma a g) - b/(1+gamma b g). Boundary c*(rho,s) = 1/gamma solving e(gamma) = -s."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
def edge(rho,g):
    a,b=(1+rho)/2,(1-rho)/2
    K=lambda m: -1/m + a/(1+g*a*m) - b/(1-g*b*m)
    hi=1/(g*b)-1e-12
    r=minimize_scalar(lambda m:-K(m),bounds=(1e-12,hi),method='bounded',options={'xatol':1e-13})
    return K(r.x)
def cstar(rho,s):
    f=lambda g: edge(rho,g)+s
    if f(0.999999)>0: return 1/0.999999 if s==0 else None  # boundary reaches k<L
    return 1/brentq(f,1e-6,0.999999)
if __name__=="__main__":
 rng=np.random.default_rng(51)
 rho=0.6
 for s in [0.0,0.05,0.1,0.2,0.4]:
     cs=cstar(rho,s)
     if cs is None: print(f"s={s}: LoD holds for all k>=L (boundary below 1)"); continue
     L=150; line=[]
     for f in [0.9,1.0,1.1]:
         k=int(round(f*cs*L)); ok=0
         for _ in range(80):
             Z1=rng.standard_normal((L,k)); Z2=rng.standard_normal((L,k))
             M=(0.8*Z1@Z1.T-0.2*Z2@Z2.T)/k*1.0
             a,b=(1+rho)/2,(1-rho)/2; M=(a*Z1@Z1.T-b*Z2@Z2.T)/k + s*np.eye(L)
             ok+=np.linalg.eigvalsh(M)[0]>0
         line.append(f"{f}c*:{ok/80:.2f}")
     print(f"rho={rho} s={s}: c*={cs:.3f} ", " ".join(line), flush=True)
