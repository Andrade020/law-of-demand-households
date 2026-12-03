"""(2026-12-02) Corner-consistent imputation: h_ij = 0 for non-buyers (s_ij=0); for buyers
h_ij = s_ij + beta_j^int(ln w_i), beta^int from weighted cubic regression of s_j on ln w (and ln size) AMONG
BUYERS; then adding-up 1·h_i = 1 restored by adding (1 - sum h_i) * s_i. Certificate evaluated on the subspace
of goods with >= 1 buyer in the market (inactive goods: zero rows/cols, weak LoD trivially)."""
import numpy as np, pandas as pd
from e1_pof_certificate import base, rng
def load_int(level):
    d=pd.read_csv(base%level); cats=[c for c in d.columns if c[0]=='c' and c[1:5].isdigit()]
    d=d[d.consumo_total>0].reset_index(drop=True)
    w=d.consumo_total.to_numpy(float); S=d[cats].to_numpy(float)/w[:,None]
    lw=np.log(w); z=(lw-lw.mean())/lw.std(); ln_n=np.log(d.n_pessoas.clip(lower=1).to_numpy(float))
    Z=np.c_[np.ones_like(z),z,z**2,z**3,ln_n]; dZ=np.c_[np.zeros_like(z),np.ones_like(z),2*z,3*z**2,np.zeros_like(z)]/lw.std()
    pw=d.PESO_FINAL.to_numpy(float); H=np.zeros_like(S)
    for j in range(S.shape[1]):
        b=S[:,j]>0
        if b.sum()<30: continue
        sw=np.sqrt(pw[b])[:,None]; coef=np.linalg.lstsq(Z[b]*sw,S[b,j][:,None]*sw,rcond=None)[0]
        H[b,j]=S[b,j]+(dZ[b]@coef).ravel()
    H+= (1-H.sum(1))[:,None]*S
    return S,H,w,pw/pw.sum(),cats
def prob_pd_active(S,H,w,p,k,reps):
    ok=0
    for _ in range(reps):
        idx=rng.choice(len(w),size=k,p=p); s=S[idx];h=H[idx];ww=w[idx]
        act=(s>0).any(0); s=s[:,act];h=h[:,act]
        M=(h*ww[:,None]).T@s; M=(M+M.T)/(2*k); ok+=np.linalg.eigvalsh(M)[0]>0
    return ok/reps
if __name__=="__main__":
    for level in [3,4,5,6]:
        S,H,w,p,cats=load_int(level); L=S.shape[1]
        row=[]
        for c in [0.5,1,1.5,2,3,5,8,12,20]:
            k=int(c*L); row.append(f"{c}:{prob_pd_active(S,H,w,p,k,150 if k<3000 else 50):.2f}")
        print(f"level {level} L={L} (intensive imputation, active goods): k/L ", " ".join(row),flush=True)
