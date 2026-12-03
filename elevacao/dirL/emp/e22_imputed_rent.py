"""(2026-12-03) Sensitivity of Table 1 (132 categories) to imputed rent.

Imputed rent ("aluguel nao monetario", code 1102012) is its own category with 132 categories. In the 300 markets of
Table 1 with 132 categories (k = 396, same draws as e20), under the additive cubic, multiplicative cubic and PPML
imputations:
(1) Fixed rent price: keep the original budget and imputation and drop the imputed-rent category from the bought
    categories, i.e. test the certificate on price changes that leave the imputed rent price unchanged (a principal
    submatrix, so the pass rate can only rise).
(2) Budget without imputed rent: subtract imputed rent from the budget, drop its category, and reestimate the Engel
    curves with the same first stage (income as instrument) and the same second-stage forms. Units whose budget
    becomes nonpositive are excluded from estimation and are checked to be absent from the 300 markets.
Reports pass counts and the 90th percentile of the substitution margin in (2).
Outputs: e22_log.txt
"""
import numpy as np, pandas as pd
import e6_revision as E
import e9_full_margin as F
from e10_population_tests import classify
from e13_whitened_margin import draws
from e20_aggregation import imps

log = []


def say(m):
    print(m, flush=True); log.append(m)


def cert_active(S, H, w, idx, drop=None):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    act = (s > 0).sum(0) > 0
    if drop is not None:
        act[drop] = False
    s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    return classify(M) == 1


def impute_norent(level, form):
    """As e15.impute (cubic) and e17.impute_ppml, with imputed rent removed from the budget and the categories."""
    d = pd.read_csv(E.BASE % level)
    cats = [c for c in d.columns if c[0] == 'c' and c[1:5].isdigit()]
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    rent = [c for c in cats if c.startswith('c1102012')]
    assert len(rent) == 1, rent
    assert np.allclose(d[rent[0]].to_numpy(float), d.aluguel_estimado.fillna(0).to_numpy(float))
    keep = [c for c in cats if c != rent[0]]
    w = (d.consumo_total - d[rent[0]]).to_numpy(float)
    ok = w > 0
    S = np.zeros((len(d), len(keep))); S[ok] = d.loc[ok, keep].to_numpy(float) / w[ok, None]
    lw = np.log(w[ok]); ly = np.log(d.renda_total_anual.to_numpy(float)[ok])
    ln_n = np.log(d.n_pessoas.clip(lower=1).to_numpy(float)[ok]); pw = d.PESO_FINAL.to_numpy(float)[ok]
    sd = lw.std(); z = (lw - lw.mean()) / sd; zy = (ly - ly.mean()) / ly.std()
    Fm = np.c_[np.ones_like(zy), zy, zy**2, zy**3, ln_n]; sw = np.sqrt(pw)[:, None]
    v = z - (Fm @ np.linalg.lstsq(Fm * sw, z[:, None] * sw, rcond=None)[0]).ravel()
    Z = np.c_[np.ones_like(z), z, z**2, z**3, ln_n, v]
    dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2 * z, 3 * z**2, np.zeros_like(z), np.zeros_like(z)] / sd
    So = S[ok]; Ho = np.zeros_like(So); pwn = pw / pw.mean()
    for j in range(So.shape[1]):
        b = So[:, j] > 0
        if b.sum() < 30:
            continue
        if form == 'ppml':
            Zb, y, wb = Z[b], So[b, j], pwn[b]
            beta = np.linalg.lstsq(Zb * np.sqrt(wb)[:, None], np.log(y) * np.sqrt(wb), rcond=None)[0]
            for _ in range(100):
                eta = Zb @ beta; mu = np.exp(eta)
                ww = wb * mu; zz = eta + (y - mu) / mu
                new = np.linalg.solve((Zb * ww[:, None]).T @ Zb, (Zb * ww[:, None]).T @ zz)
                if np.max(np.abs(new - beta)) < 1e-10:
                    beta = new; break
                beta = new
            Ho[b, j] = So[b, j] * (1 + dZ[b] @ beta)
        else:
            y = So[b, j] if form == 'add' else np.log(So[b, j])
            coef = np.linalg.lstsq(Z[b] * sw[b], y[:, None] * sw[b], rcond=None)[0].ravel()
            slope = dZ[b] @ coef
            Ho[b, j] = So[b, j] + slope if form == 'add' else So[b, j] * (1 + slope)
    Ho += (1 - Ho.sum(1))[:, None] * So
    H = np.zeros_like(S); H[ok] = Ho
    return S, H, np.where(ok, w, np.nan), ok, cats.index(rent[0])


if __name__ == '__main__':
    S6, H6, w, p, cell = imps(6)
    rng = np.random.default_rng(20261216 + 10 * 6 + 3)
    idx6 = list(draws(p, cell, S6.shape[1], [1, 2, 3], 3, 300, rng))
    forms = {'additive': 'add', 'mult': 'mult', 'ppml': 'ppml'}
    for name, form in forms.items():
        Sn, Hn, wn, ok, jr = impute_norent(6, form)
        assert all(ok[i].all() for i in idx6)
        base = np.array([cert_active(S6, H6[name], w, i) for i in idx6])
        fixed = np.array([cert_active(S6, H6[name], w, i, drop=jr) for i in idx6])
        nor = np.array([cert_active(Sn, Hn, wn, i) for i in idx6])
        sig = np.array([F.margin_full(Sn, Hn, wn, i)[1] for i in idx6])
        say(f'{name}: units with nonpositive budget without rent {(~ok).sum()} (none in the markets); '
            f'original {base.sum()}/300; rent price fixed {fixed.sum()}/300; budget without imputed rent, reestimated '
            f'{nor.sum()}/300; margin 90th pct without imputed rent {np.percentile(sig, 90):.4f}')
    open('e22_log.txt', 'w', encoding='utf-8').write('\n'.join(log) + '\n')
