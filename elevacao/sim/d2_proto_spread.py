"""Prototype (2026-12-02): finite-k Hildenbrand income-effect channel.
Households: f = w*s(w), shares s = softmax(a + b log w), p = 1 (local).
A_i = (d_w f_i) f_i^T ; Hildenbrand sufficient condition: sym(mean A) positive definite.
Question: P(lambda_min(sym A_k) > 0) as a function of k and L."""
import numpy as np
rng=np.random.default_rng(20261202)
def draw(n,L,tau=0.6):
    a=rng.standard_normal((n,L)); b=tau*rng.standard_normal((n,L)); lw=0.5*rng.standard_normal(n)
    z=a+b*lw[:,None]; s=np.exp(z-z.max(1,keepdims=True)); s/=s.sum(1,keepdims=True)
    w=np.exp(lw); f=w[:,None]*s
    bb=(s*b).sum(1,keepdims=True); dwf=s+s*(b-bb)        # d/dw (w s(w))
    return f,dwf
if __name__=="__main__":
 for L in [5,10,20,40]:
     f,d=draw(200000,L); A=(d.T@f)/len(f); lam=np.linalg.eigvalsh((A+A.T)/2)
     out=[]
     for k in [L//2, L, 2*L, 4*L, 8*L, 16*L, 32*L]:
         nrep=400; ok=0
         for _ in range(nrep):
             f,d=draw(k,L); Ak=(d.T@f)/k; ok+= np.linalg.eigvalsh((Ak+Ak.T)/2)[0]>0
         out.append((k, ok/nrep))
     print(f"L={L} lam_min(E)={lam[0]:.4f} lam_max={lam[-1]:.3f} ", " ".join(f"k={k}:{p:.2f}" for k,p in out))
