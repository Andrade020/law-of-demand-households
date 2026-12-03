"""(2026-12-02) Data for paper figures 1-3 (fixed seeds). Output CSVs in this folder.
Fig1: P(M_k PD) vs k/L, separable Gaussian benchmark. Fig3: rich-household collapse + k50/L growth."""
import numpy as np, pandas as pd, sys, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
rng=np.random.default_rng(20261202)
def cstar(r): return 1/(1-np.sqrt(1-r*r))
def P_sep(rho,L,k,reps,w=None):
    ok=0
    for _ in range(reps):
        S=rng.standard_normal((L,k)); H=rho*S+np.sqrt(1-rho**2)*rng.standard_normal((L,k))
        ww=np.ones(k) if w is None else w(k)
        M=((H*ww)@S.T+(S*ww)@H.T)/(2*k); ok+=np.linalg.eigvalsh(M)[0]>0
    return ok/reps
rows=[]
for rho in [0.95,0.8,0.6]:
    cs=cstar(rho)
    for f in np.linspace(0.7,1.3,13):
        k=int(round(f*cs*200)); rows.append(('A',rho,200,k/200,f,P_sep(rho,200,k,200)))
for L in [25,100,400]:
    cs=cstar(0.8)
    for f in np.linspace(0.7,1.3,13):
        k=int(round(f*cs*L)); rows.append(('B',0.8,L,k/L,f,P_sep(0.8,L,k,200 if L<400 else 80)))
    print('fig1 L',L,flush=True)
pd.DataFrame(rows,columns=['panel','rho','L','kL','f','P']).to_csv('fig1_threshold.csv',index=False)
# Fig3a rich household collapse
from scipy.optimize import brentq
def m0(rho,g):
    a,b=(1+rho)/2,(1-rho)/2
    f=lambda m: m*(a/(1+a*g*m)-b/(1-b*g*m))-1
    ms=np.linspace(1e-6,1/(b*g)*(1-1e-9),200000); v=f(ms); i=np.where(np.diff(np.sign(v))!=0)[0][0]
    return brentq(f,ms[i],ms[i+1])
rows=[]; rho=0.8; b=0.1
for c in [3.5,5.0,8.0]:
    L=150; k=int(c*L); g=L/k; Wc=1/(b*g*m0(rho,g))
    for f in np.linspace(0.5,1.6,12):
        W=f*Wc; wf=lambda kk,W=W: np.r_[W,np.ones(kk-1)]
        rows.append((c,Wc,f,P_sep(rho,L,k,100,wf)))
    print('fig3a c',c,flush=True)
pd.DataFrame(rows,columns=['kL','Wcrit','f','P']).to_csv('fig3a_rich.csv',index=False)
# Fig3b k50/L vs L
def k50(L,wd,reps):
    lo,hi=1.0,40.0
    for _ in range(10):
        mid=(lo+hi)/2
        if P_sep(0.8,L,int(mid*L),reps,wd)>=0.5: hi=mid
        else: lo=mid
    return (lo+hi)/2
dists={'Uniform [0.5,1.5]':lambda k: rng.uniform(0.5,1.5,k),
       'Lognormal, sigma=1':lambda k: np.exp(rng.standard_normal(k)),
       'Pareto, alpha=2.5':lambda k: rng.random(k)**(-1/2.5)}
rows=[]
for name,wd in dists.items():
    for L in [25,50,100,200,400]:
        rows.append((name,L,k50(L,wd,60 if L<=100 else 30))); print(name,L,rows[-1][-1],flush=True)
pd.DataFrame(rows,columns=['dist','L','k50L']).to_csv('fig3b_growth.csv',index=False)
