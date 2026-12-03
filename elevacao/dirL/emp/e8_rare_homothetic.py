"""(2026-12-02) Robustness: local markets (e7 design), level 4 (L=59). Impose homothetic marginal shares
(h = s) on the 12 least purchased categories and compare certificate pass rates. Also prints sample size."""
import numpy as np
import e6_revision as E
import e7_local as F

F.rng = np.random.default_rng(20261206); E.rng = F.rng
S, H, w, p, cell = F.load_cells(4)
print('consumer units used:', len(w))
freq = (p[:, None] * (S > 0)).sum(0)
rare = np.argsort(freq)[:12]
H2 = H.copy(); H2[:, rare] = S[:, rare]
H2 += (1 - H2.sum(1))[:, None] * S
for c in [2, 3, 5, 8]:
    k = int(c * 59); r1 = []; r2 = []
    while len(r1) < 200:
        idx = F.draw_local(p, cell, k)
        if idx is None:
            continue
        r1.append(E.market(S, H, w, idx)[0]); r2.append(E.market(S, H2, w, idx)[0])
    print(f'k/L={c}: baseline {np.mean(r1):.2f}  homothetic on 12 rarest {np.mean(r2):.2f}', flush=True)
