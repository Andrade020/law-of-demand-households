"""(2026-12-03) Logged support for several numbers of Section 7 and S5.

(A) Full-sample certificate (lambda_min relative to lambda_max of the wealth-weighted income-effect matrix and mean penalty)
    for the additive spline imputation at 11, 59, 88, 132 categories and PPML at 88 categories.
(B) Imputed rent share of the weighted consumption budget; weighted partial R^2 of the income terms in the first stage.
(C) Budget shares of the buyers with the most extreme additive imputed elasticities (59 and 132 categories).
(D) Certificate on all 59 goods in the e12 run (S5, "Goods with few buyers").
Outputs: e21_log.txt
"""
import numpy as np, pandas as pd
import e6_revision as E
from e10_population_tests import population
from e15_imputations import impute
from e17_ppml_schur import impute_ppml

log = []


def say(m):
    print(m, flush=True); log.append(m)


if __name__ == '__main__':
    for lv in [3, 4, 5, 6]:
        S, H, w, p, _, _ = impute(lv, 'add', 'rcs')
        lam, rel, pen, mmin = population(S, H, w, p)
        wt = p * w; wt = wt / wt.sum(); M = (H * wt[:, None]).T @ S; ev = np.linalg.eigvalsh((M + M.T) / 2)
        say(f'(A) level {lv} L={S.shape[1]} additive spline: full sample PD {ev[0] > 0}, lambda_min/lambda_max {ev[0] / ev[-1]:.2e}, mean penalty {pen:.3f}')
    S, H, w, p, _ = impute_ppml(5)
    lam, rel, pen, mmin = population(S, H, w, p)
    wt = p * w; wt = wt / wt.sum(); M = (H * wt[:, None]).T @ S; ev = np.linalg.eigvalsh((M + M.T) / 2)
    say(f'(A) level 5 L={S.shape[1]} ppml: full sample PD {ev[0] > 0}, lambda_min/lambda_max {ev[0] / ev[-1]:.2e}, mean penalty {pen:.3f}')

    d = pd.read_csv(E.BASE % 3); d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)]
    pw = d.PESO_FINAL.to_numpy(float)
    say(f'(B) units {len(d)}; imputed rent share of weighted total consumption {(pw * d.aluguel_estimado).sum() / (pw * d.consumo_total).sum():.4f}')
    lw = np.log(d.consumo_total.to_numpy(float)); ly = np.log(d.renda_total_anual.to_numpy(float))
    ln = np.log(d.n_pessoas.clip(lower=1).to_numpy(float)); z = (ly - ly.mean()) / ly.std(); sw = np.sqrt(pw / pw.mean())

    def rss(X):
        b = np.linalg.lstsq(X * sw[:, None], lw * sw, rcond=None)[0]; return (((lw - X @ b) * sw) ** 2).sum()
    r1 = rss(np.c_[np.ones_like(z), z, z ** 2, z ** 3, ln]); r0 = rss(np.c_[np.ones_like(z), ln])
    say(f'(B) first stage: weighted partial R^2 of the cubic in log income {1 - r1 / r0:.4f}')

    for lv in [4, 6]:
        S, H, w, p, _, _ = impute(lv, 'add', 'cubic')
        b = S > 0; el = np.where(b, H / np.where(b, S, 1), np.nan)
        e = el[b]; s = S[b]
        for thr in [-100, -10]:
            sel = e < thr
            say(f'(C) level {lv} additive: buyer observations with elasticity < {thr}: {sel.sum()}, max budget share among them {s[sel].max():.5f}; '
                f'min elasticity {e.min():.1f} at budget share {s[np.argmin(e)]:.6f}')

    r = pd.read_csv('e12_results.csv')
    q = r[(r.level == 4) & (r.kL == 3)]
    say(f'(D) e12 run, 59 categories, k/L=3, {len(q)} markets: all goods bought {q.all_bought.mean():.3f}; '
        f'certificate on all 59 goods {(q.passed & q.all_bought).mean():.3f}; active pass {q.passed.mean():.3f}')
    open('e21_log.txt', 'w').write('\n'.join(log) + '\n')
