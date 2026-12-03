"""(2026-12-02) One rich household of weight W among k unit-weight households (separable Gaussian, rho).
Prediction: negative outlier (PD lost) iff b*W*gamma*m(0) > 1, m(0) = positive root of
m = 1/( a/(1+a g m) - b/(1-b g m) ), g = L/k.   (Sherman-Morrison on the negative rank-one part)."""
import numpy as np
from scipy.optimize import brentq
rng=np.random.default_rng(61)
def m0(rho,g):
    a,b=(1+rho)/2,(1-rho)/2
    f=lambda m: m*(a/(1+a*g*m)-b/(1-b*g*m))-1
    hi=1/(b*g)*(1-1e-9)
    ms=np.linspace(1e-6,hi,200000); v=f(ms); i=np.where(np.diff(np.sign(v))!=0)[0][0]
    return brentq(f,ms[i],ms[i+1])
rho=0.8; a,b=(1+rho)/2,(1-rho)/2
for c in [3.5,5.0,8.0]:
    L=150; k=int(c*L); g=L/k; m=m0(rho,g); Wc=1/(b*g*m)
    line=[]
    for f in [0.7,0.9,1.1,1.4]:
        W=f*Wc; ok=0; n=60
        for _ in range(n):
            S=rng.standard_normal((L,k)); H=rho*S+np.sqrt(1-rho**2)*rng.standard_normal((L,k))
            w=np.ones(k); w[0]=W
            M=((H*w)@S.T+(S*w)@H.T)/(2*k); ok+=np.linalg.eigvalsh(M)[0]>0
        line.append(f"{f}Wc:{ok/n:.2f}")
    print(f"k/L={c}: m(0)={m:.3f} W_crit={Wc:.2f} (x mean wealth)  P(PD): "+" ".join(line), flush=True)
