"""(2026-12-03) Additional checks of the empirical section.

(A) PPML imputation (Santos Silva and Tenreyro 2006): among buyers, Poisson pseudo-likelihood of the budget share on the
    same regressors as the multiplicative model (cubic in log expenditure, log household size, control-function residual),
    survey weights; h = s (1 + d ln E[s|x] / d ln x). Avoids the retransformation bias of the log-share regression.
    Reports negative marginal shares, elasticity percentiles, full-sample certificate, certificate by cell (coverage-aware),
    and the paired 300-market comparison with the same draws as e15 part B.
(B) Schur decomposition of failures in the paired draws (59 and 132 categories, k/L = 3), for the additive, multiplicative,
    multiplicative-spline and PPML imputations. Rare = active goods with at most three buyers in the market, common = the
    other active goods. For each failing market: the common block alone fails; or both principal blocks pass separately but
    the joint matrix fails (the Schur penalty D_R - V'A^{-1}V changes the sign); or the common block passes and the rare
    block fails.
(C) Margin statistics of the paired runs, by imputation (90th percentile and maximum).
Outputs: e17_log.txt
"""
import numpy as np, pandas as pd
import e9_full_margin as F
from e10_population_tests import classify, population, population_detail
from e13_whitened_margin import draws
from e15_imputations import impute
import e6_revision as E

log = []


def say(m):
    print(m, flush=True); log.append(m)


def impute_ppml(level):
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
    dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2 * z, 3 * z**2, np.zeros_like(z), np.zeros_like(z)] / sd
    H = np.zeros_like(S); pwn = pw / pw.mean()
    for j in range(S.shape[1]):
        b = S[:, j] > 0
        if b.sum() < 30:
            continue
        Zb, y, wb = Z[b], S[b, j], pwn[b]
        beta = np.linalg.lstsq(Zb * np.sqrt(wb)[:, None], np.log(y) * np.sqrt(wb), rcond=None)[0]
        for _ in range(100):   # IRLS for the Poisson pseudo-likelihood
            eta = Zb @ beta; mu = np.exp(eta)
            ww = wb * mu; zz = eta + (y - mu) / mu
            new = np.linalg.solve((Zb * ww[:, None]).T @ Zb, (Zb * ww[:, None]).T @ zz)
            if np.max(np.abs(new - beta)) < 1e-10:
                beta = new; break
            beta = new
        H[b, j] = S[b, j] * (1 + dZ[b] @ beta)
    H += (1 - H.sum(1))[:, None] * S
    cell = (d.UF.astype(int) * 10 + d.TIPO_SITUACAO_REG.astype(int)).to_numpy()
    return S, H, w, pw / pw.sum(), cell


def schur_class(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    nb = (s > 0).sum(0); act = nb > 0; nb = nb[act]; s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    res = classify(M)
    if res == 1:
        return 'pass', res
    rare = nb <= 3; com = ~rare
    if com.sum() and classify(M[np.ix_(com, com)]) != 1:
        return 'common block fails', res
    if rare.sum() and classify(M[np.ix_(rare, rare)]) != 1:
        return 'rare block fails', res
    return 'both pass, Schur penalty', res


if __name__ == '__main__':
    full = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    for lv in [3, 4, 6]:
        S, Hp, w, p, cell = impute_ppml(lv); L = S.shape[1]
        buy = S > 0; el = Hp[buy] / S[buy]; q = np.quantile(el, [0.01, 0.5, 0.99])
        lam, rel, pen, mmin = population(S, Hp, w, p)
        kmax = int(max(full[lv]) * L); sizes = pd.Series(cell).value_counts(); elig = sizes[sizes >= 3 * kmax].index
        r = np.array([population_detail(S[cell == c], Hp[cell == c], w[cell == c], p[cell == c]) for c in elig], float)
        say(f'(A) level {lv} L={L} ppml: negative marginal shares {((Hp < 0) & buy).sum() / buy.sum():.4f}; elasticity 1/50/99 pct '
            f'{q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}, min {el.min():.2f}; full sample PD {mmin > 0} (lambda_min {mmin:.2e}), mean penalty {pen:.3f}; '
            f'cells {len(elig)}: covered {int(r[:, 0].sum())}, all-goods pass {int((r[:, 1] == 1).sum())}, active pass {int((r[:, 2] == 1).sum())}')
        imps = {'additive': impute(lv, 'add', 'cubic')[1], 'mult': impute(lv, 'mult', 'cubic')[1],
                'mult_rcs': impute(lv, 'mult', 'rcs')[1], 'ppml': Hp}
        rng = np.random.default_rng(20261216 + 10 * lv + 3)    # same draws as e15 part B, k/L = 3
        idxs = list(draws(p, cell, L, full[lv], 3, 300, rng))
        for name, H in imps.items():
            out = [schur_class(S, H, w, idx) for idx in idxs]
            cls = pd.Series([o[0] for o in out]).value_counts()
            ind = sum(o[1] == 0 for o in out)
            sig = np.array([F.margin_full(S, H, w, idx)[1] for idx in idxs])
            say(f'(B,C) level {lv} k/L=3 {name}: pass {cls.get("pass", 0) / 300:.3f} (indeterminate {ind}); failing {300 - cls.get("pass", 0)}: '
                f'common block fails {cls.get("common block fails", 0)}, both blocks pass but joint fails {cls.get("both pass, Schur penalty", 0)}, '
                f'rare block fails {cls.get("rare block fails", 0)}; margin q90 {np.quantile(sig, 0.9):.3f}, max {sig.max():.3f}')
        del imps
    open('e17_log.txt', 'w').write('\n'.join(log) + '\n')
