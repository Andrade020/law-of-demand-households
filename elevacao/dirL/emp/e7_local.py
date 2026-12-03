"""(2026-12-02) Local markets: households drawn WITHOUT replacement within UF x urban/rural cells
(common-price proxy), cell chosen with probability proportional to its population weight.
Control-function Engel imputation (e6_revision.load). Reports certificate pass rate and the margin
sigma* (minimal CES-type substitution elasticity) by households per category.
Output: e7_results.csv"""
import numpy as np, pandas as pd
import e6_revision as E

rng = np.random.default_rng(20261205)
E.rng = rng


def load_cells(level):
    S, H, w, p, strata, cats = E.load(level, 'cf')
    d = pd.read_csv(E.BASE % level, usecols=['UF', 'TIPO_SITUACAO_REG', 'consumo_total', 'renda_total_anual'])
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    cell = (d.UF.astype(int) * 10 + d.TIPO_SITUACAO_REG.astype(int)).to_numpy()
    return S, H, w, p, cell


def draw_local(p, cell, k):
    c = cell[rng.choice(len(p), p=p)]
    pool = np.where(cell == c)[0]
    if len(pool) < k:
        return None
    pp = p[pool] / p[pool].sum()
    return pool[rng.choice(len(pool), size=k, replace=False, p=pp)]


if __name__ == '__main__':
    rows = []
    for level in [3, 4, 5, 6]:
        S, H, w, p, cell = load_cells(level); L = S.shape[1]
        sizes = pd.Series(cell).value_counts()
        print(f'level {level} L={L}: {len(sizes)} cells, size min/median/max = {sizes.min()}/{int(sizes.median())}/{sizes.max()}', flush=True)
        for c in [1, 1.5, 2, 3, 5, 8, 12, 20]:
            k = int(c * L); res = []
            tries = 0
            while len(res) < (200 if k < 1500 else 60) and tries < 2000:
                tries += 1
                idx = draw_local(p, cell, k)
                if idx is None:
                    continue
                res.append(E.market(S, H, w, idx))
            if not res:
                continue
            cert = np.mean([r[0] for r in res]); sig = np.array([r[1] for r in res])
            rows.append((level, L, c, len(res), cert, np.median(sig), np.quantile(sig, 0.9), sig.max()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=['level', 'L', 'kL', 'n', 'P', 'sig_med', 'sig_q90', 'sig_max']).to_csv('e7_results.csv', index=False)
