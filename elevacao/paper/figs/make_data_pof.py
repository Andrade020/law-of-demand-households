"""(2026-12-02) Data for paper figure 4 (POF): certificate probability by k/L and level (corner-consistent
imputation), and by minimum number of buyers (L=59). Fixed seed."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'../../dirL/emp')
import e4_intensive as E
E.rng=np.random.default_rng(20261203); rng=E.rng
rows=[]
for level in [3,4,5,6]:
    S,H,w,p,cats=E.load_int(level); L=S.shape[1]
    for c in [0.5,1,1.5,2,3,5,8,12,20,30]:
        k=int(c*L); reps=300 if k<1500 else (120 if k<3000 else 60)
        rows.append((level,L,c,E.prob_pd_active(S,H,w,p,k,reps),reps)); print(rows[-1],flush=True)
pd.DataFrame(rows,columns=['level','L','kL','P','reps']).to_csv('fig4a_pof.csv',index=False)
S,H,w,p,cats=E.load_int(4); L=S.shape[1]; recs=[]
for c in [2,3,5,8,12,20,30]:
    k=int(c*L)
    for _ in range(300 if k<1500 else 120):
        idx=rng.choice(len(w),size=k,p=p); s=S[idx];h=H[idx];ww=w[idx]
        nb=(s>0).sum(0); act=nb>0; s=s[:,act];h=h[:,act]
        M=(h*ww[:,None]).T@s; M=(M+M.T)/(2*k); recs.append((c,nb[act].min(),np.linalg.eigvalsh(M)[0]>0))
pd.DataFrame(recs,columns=['kL','minbuyers','PD']).to_csv('fig4b_buyers.csv',index=False)
print('done')
