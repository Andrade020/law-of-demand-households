"""(2026-12-02) Additional checks of the empirical section.

(A) Rare goods or imputation noise?  Re-impute Engel slopes with
    (a) positive-part Stein shrinkage of each category's slope coefficients (z, z^2, z^3) toward zero
        (homothetic), factor max(0, 1 - q/W) with W the heteroskedasticity-robust Wald statistic, q = 3;
    (b) a higher minimum number of buyers: categories with fewer than 300 buyers get homothetic h = s.
    Run the local-market design of e9 at levels 3, 4, 6. Report the share of negative marginal shares,
    the income-elasticity quantiles, the pass rate and the margin.
(B) Population certificate within each eligible cell (all sampled units of the cell, survey weights).
Outputs: e11_results.csv, e11_log.txt
"""
import numpy as np, pandas as pd
import e6_revision as E
import e9_full_margin as F
from e10_population_tests import population, population_detail

rng = np.random.default_rng(20261210)
E.rng = rng; F.rng = rng


def load_variant(level, variant, minbuy=300):
    d = pd.read_csv(E.BASE % level)
    cats = [c for c in d.columns if c[0] == 'c' and c[1:5].isdigit()]
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    w = d.consumo_total.to_numpy(float); S = d[cats].to_numpy(float) / w[:, None]
    lw = np.log(w); ly = np.log(d.renda_total_anual.to_numpy(float))
    ln_n = np.log(d.n_pessoas.clip(lower=1).to_numpy(float)); pw = d.PESO_FINAL.to_numpy(float)
    sd = lw.std(); z = (lw - lw.mean()) / sd; zy = (ly - ly.mean()) / ly.std()
    Fm = np.c_[np.ones_like(zy), zy, zy**2, zy**3, ln_n]; sw = np.sqrt(pw)[:, None]
    v = z - (Fm @ np.linalg.lstsq(Fm * sw, z[:, None] * sw, rcond=None)[0]).ravel()
    Z = np.c_[np.ones_like(z), z, z**2, z**3, ln_n, v]
    dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2*z, 3*z**2, np.zeros_like(z), np.zeros_like(z)] / sd
    H = np.zeros_like(S); shrink = []; fixed = np.zeros(S.shape[1], bool)
    for j in range(S.shape[1]):
        b = S[:, j] > 0; nb = b.sum()
        if nb < 30 or (variant in ('minbuy', 'minbuy_old') and nb < minbuy):
            H[b, j] = S[b, j]; fixed[j] = variant == 'minbuy' and nb >= 30; continue
        X = Z[b] * sw[b]; y = S[b, j] * sw[b, 0]
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        if variant == 'shrink':
            e = y - X @ coef
            XtXi = np.linalg.pinv(X.T @ X)
            V = XtXi @ (X.T * e**2) @ X @ XtXi          # HC0 sandwich
            sl = [1, 2, 3]
            W = coef[sl] @ np.linalg.solve(V[np.ix_(sl, sl)], coef[sl])
            f = max(0.0, 1 - 3 / W); coef = coef.copy(); coef[sl] *= f; shrink.append(f)
        H[b, j] = S[b, j] + dZ[b] @ coef
    if variant == 'minbuy':
        # (2026-12-02) keep h_j = s_j exactly on the treated categories: the adding-up residual is
        # allocated in proportion to s over the other categories only (earlier version 'minbuy_old'
        # allocated it over all categories, which undid h_j = s_j on the treated ones)
        oth = ~fixed; so = S[:, oth]; den = so.sum(1); resid = 1 - H.sum(1)
        H[:, oth] += np.where(den[:, None] > 0, resid[:, None] * so / np.where(den > 0, den, 1)[:, None], 0)
    else:
        H += (1 - H.sum(1))[:, None] * S
    return S, H, np.array(shrink)


def describe(S, H):
    buy = S > 0
    el = (H[buy] / S[buy])
    return ((H < 0) & buy).sum() / buy.sum(), np.quantile(el, [0.01, 0.5, 0.99]), el.min()


if __name__ == '__main__':
    designs = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    out, log = [], []
    for level, grid in designs.items():
        S, H, w, p, cell, cats = F.load_all(level)
        L = S.shape[1]
        # (B) population certificate by eligible cell
        kmax = int(max(grid) * L); sizes = pd.Series(cell).value_counts()
        elig = sizes[sizes >= 3 * kmax].index
        res = []
        for c in elig:
            m = cell == c
            lam, rel, pen, mmin = population(S[m], H[m], w[m], p[m])
            # (2026-12-02 fix) coverage-aware classification: a good no unit of the cell buys gives a zero row,
            # so the all-goods test fails exactly instead of being decided by the rounding sign of a zero eigenvalue
            cov, r_all, r_act = population_detail(S[m], H[m], w[m], p[m])
            res.append((c, m.sum(), cov, r_all == 1, r_act == 1, pen))
        r = pd.DataFrame(res, columns=['cell', 'n', 'cover', 'pd_all', 'pd_active', 'pen'])
        log.append(f'level {level} L={L}: {len(r)} eligible cells (n {r.n.min()}-{r.n.max()}); all goods bought in '
                   f'{r.cover.sum()}; all-goods certificate {r.pd_all.sum()}; active-goods certificate {r.pd_active.sum()}')
        print(log[-1], flush=True)
        # (A) imputation variants
        for variant in ['shrink', 'minbuy']:
            S2, H2, sh = load_variant(level, variant)
            neg, q, mn = describe(S2, H2)
            extra = f', shrink factor median {np.median(sh):.2f}, share fully shrunk {(sh == 0).mean():.2f}' if len(sh) else ''
            log.append(f'level {level} {variant}: negative marginal shares {neg:.3f}; elasticity 1/50/99 pct '
                       f'{q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}, min {mn:.1f}{extra}')
            print(log[-1], flush=True)
            out += F.run(level, H2, S2, w, p, cell, grid, 200, variant)
    pd.DataFrame(out).to_csv('e11_results.csv', index=False)
    open('e11_log.txt', 'w').write('\n'.join(log) + '\n')
