"""(2026-12-02) Parametric closed form of the left edge of aW+ - bW- (a=(1+rho)/2, b=(1-rho)/2):
 parameter v>0:  u = a v/(a v + b(1+v)),  gamma = u^2 + v^2,  edge x = a(1-u)(1-gamma/u) - b(1+v).
Phase boundary with substitution shift s: x = -s, c* = 1/gamma."""
import numpy as np
from scipy.optimize import brentq
from t3_shift import cstar as cstar_num
def param(rho,v):
    a,b=(1+rho)/2,(1-rho)/2
    u=a*v/(a*v+b*(1+v)); g=u*u+v*v; x=a*(1-u)*(1-g/u)-b*(1+v)
    return g,x
def cstar_param(rho,s):
    f=lambda v: param(rho,v)[1]+s
    vs=np.linspace(1e-6,3,30001); xs=np.array([param(rho,v)[1] for v in vs]); gs=np.array([param(rho,v)[0] for v in vs])
    ok=gs<1
    j=np.where(ok)[0]; idx=j[np.argmin(abs(xs[j]+s))]
    v=brentq(f,vs[max(idx-1,0)],vs[min(idx+1,len(vs)-1)]) if f(vs[max(idx-1,0)])*f(vs[min(idx+1,len(vs)-1)])<0 else vs[idx]
    return 1/param(rho,v)[0]
for rho in [0.6,0.8]:
    print(rho,[ (s, round(cstar_param(rho,s),4), round(cstar_num(rho,s),4)) for s in [0,0.05,0.1,0.2,0.4]])
# exact s=0 check
r=0.6; print("s=0 closed:",1/(1-np.sqrt(1-r*r)))
