"""(2026-12-02) Additional checks of the empirical section.

(C') Homothetic sensitivity of e13 with numerically indeterminate draws (|lmin|/lmax < 1e-10) reported
     separately: clear passes, indeterminate, and the implied range of pass rates.
(D)  'Fewer than 300 buyers' variant of e11, paired draws (300 markets, k/L = 3, levels 4 and 6):
     baseline, earlier version (residual over all goods, 'minbuy_old') and constrained version
     (h_j = s_j kept exactly, 'minbuy'). Same reporting of indeterminate draws.
Outputs: e14_log.txt
"""
import numpy as np
import e9_full_margin as F
import e11_stein_shrinkage as E11
from e13_whitened_margin import cert, draws

log = []


def say(m):
    print(m, flush=True); log.append(m)


def summarize(rows, names):
    rows = np.array(rows, float); out = []
    for i, n in enumerate(names):
        p, ind = rows[:, 2 * i], rows[:, 2 * i + 1]
        clear = ((p == 1) & (ind == 0)).sum(); nind = int(ind.sum()); N = len(rows)
        out.append(f'{n} {p.mean():.3f} (clear {clear}, indeterminate {nind}, range {clear / N:.3f}-{(clear + nind) / N:.3f})')
    return '; '.join(out)


if __name__ == '__main__':
    full = {4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    S, H, w, p, cell, cats = F.load_all(4); L = S.shape[1]
    freq = (p[:, None] * (S > 0)).sum(0); rare = np.argsort(freq)[:12]
    Hc = H.copy(); Hc[:, rare] = S[:, rare]
    oth = np.setdiff1d(np.arange(L), rare); so = S[:, oth]; den = so.sum(1); resid = 1 - Hc.sum(1)
    Hc[:, oth] += np.where(den[:, None] > 0, resid[:, None] * so / np.where(den > 0, den, 1)[:, None], 0)
    for c in [3, 5]:
        rng = np.random.default_rng(20261214 + c)   # same seeds as e13 (C)
        rows = [[*cert(S, H, w, idx), *cert(S, Hc, w, idx)] for idx in draws(p, cell, L, full[4], c, 300, rng)]
        say(f"(C') level 4 k/L={c}: " + summarize(rows, ['baseline', 'constrained homothetic 12']))
    for lv in [4, 6]:
        S, H, w, p, cell, cats = F.load_all(lv); L = S.shape[1]
        _, Ho, _ = E11.load_variant(lv, 'minbuy_old'); S2, Hn, _ = E11.load_variant(lv, 'minbuy')
        assert np.allclose(S2, S) and np.allclose(Hn.sum(1), 1)
        rng = np.random.default_rng(20261202 + lv)
        rows = [[*cert(S, H, w, idx), *cert(S, Ho, w, idx), *cert(S, Hn, w, idx)]
                for idx in draws(p, cell, L, full[lv], 3, 300, rng)]
        say(f'(D) level {lv} k/L=3 paired 300 draws: ' + summarize(rows, ['baseline', 'minbuy earlier', 'minbuy constrained']))
    open('e14_log.txt', 'w').write('\n'.join(log) + '\n')
