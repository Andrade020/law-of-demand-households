"""(2026-12-02) POF 2017-18: probability that a random market of k households certifies the Law of Demand
(M_k = sum_i w_i sym(h_i s_i^T)/k positive definite), by aggregation level L.
Identification ("common slopes"): h_i = s_i + beta(ln w_i), beta_j = d s_j / d ln w from weighted cubic
regression of s_j on ln w and ln(household size). Households sampled with prob. proportional to PESO_FINAL.
Variants: wealth weights w_i (actual) vs equal weights."""
import numpy as np, pandas as pd, sys, json
rng=np.random.default_rng(20261202)
base='../../../dados/pof2017/out/pof_uc_categorias_nivel%d.csv.gz'
def load(level):
    d=pd.read_csv(base%level)
    cats=[c for c in d.columns if c[0]=='c' and c[1:5].isdigit()]
    d=d[d.consumo_total>0].reset_index(drop=True)
    X=d[cats].to_numpy(float); w=d.consumo_total.to_numpy(float)
    S=X/w[:,None]
    lw=np.log(w); ln_n=np.log(d.n_pessoas.clip(lower=1).to_numpy(float))
    z=(lw-lw.mean())/lw.std()
    Z=np.c_[np.ones_like(z),z,z**2,z**3,ln_n]; pw=d.PESO_FINAL.to_numpy(float)
    W=np.sqrt(pw)[:,None]
    coef=np.linalg.lstsq(Z*W,S*W,rcond=None)[0]           # 5 x L
    dZ=np.c_[np.zeros_like(z),np.ones_like(z),2*z,3*z**2,np.zeros_like(z)]/lw.std()  # d/d ln w
    B=dZ@coef                                              # n x L, rows sum ~0
    H=S+B
    return S,H,w,pw/pw.sum(),cats
def prob_pd(S,H,w,p,k,reps,weighted=True):
    ok=0; n=len(w)
    for _ in range(reps):
        idx=rng.choice(n,size=k,replace=True,p=p)
        s=S[idx]; h=H[idx]; ww=w[idx] if weighted else np.ones(k)
        M=(h*ww[:,None]).T@s; M=(M+M.T)/(2*k)
        ok+= np.linalg.eigvalsh(M)[0]>0
    return ok/reps
if __name__=="__main__":
 out={}
 for level in [3,4,5,6]:
     S,H,w,p,cats=load(level); L=S.shape[1]
     res={}
     for c in [1,1.5,2,3,5,8,12,20,35,60]:
         k=int(c*L)
         if k>8000: continue
         reps=200 if k<3000 else 60
         res[c]=(prob_pd(S,H,w,p,k,reps,True),prob_pd(S,H,w,p,k,reps,False))
     out[level]={'L':L,'res':res}
     print(f"level {level} (L={L}): k/L: P(PD weighted)/P(PD equal)  "+" ".join(f"{c}:{a:.2f}/{b:.2f}" for c,(a,b) in res.items()),flush=True)
 json.dump({str(k):{'L':v['L'],'res':{str(c):r for c,r in v['res'].items()}} for k,v in out.items()},open('e1_results.json','w'),indent=1)
