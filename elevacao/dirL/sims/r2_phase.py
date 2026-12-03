"""(2026-12-02) R2b: actual LoD phase diagram in (sigma, k/L) for larger Engel heterogeneity tau.
Also report P(individual LoD) (k=1) to see if individuals violate LoD at all."""
import numpy as np
from r2_nhces import stats, rng
L=30
for tau in [1.0,1.5,2.0]:
    for sig in [0.01,0.03,0.1,0.3]:
        ind=np.mean([stats(1,L,sig,tau)[0] for _ in range(200)])
        row=[]
        for c in [0.1,0.25,0.5,1.0,1.5,2.0,3.0,5.0,8.0]:
            k=max(1,int(c*L)); r=np.array([stats(k,L,sig,tau) for _ in range(60)])
            row.append(f"{c}:{r[:,0].mean():.2f}")
        print(f"tau={tau} sigma={sig}: P(indiv LoD)={ind:.2f} | P(actual LoD) by k/L ", " ".join(row), flush=True)
