"""(2026-12-02) Empirical section: data, imputation and market draws.

(i)  Engel slopes by control function: log total expenditure is instrumented with log income
     (first stage: ln w on cubic in ln y and ln n); second stage among buyers: share on cubic in
     ln w, ln n and the first-stage residual. The derivative w.r.t. ln w is the marginal-share slope.
     Old OLS imputation kept for comparison.
(ii) Markets drawn within POF strata (common prices) vs nationally.
(iii) Margin: minimal CES-type substitution sigma* such that M + sigma (diag(xbar) - G) > 0 on the
     tangent space of active goods, G = sum w s s^T / k. sigma* = max(0, lambda_max(-M, B)).
     Certificate <=> sigma* = 0.
Outputs: e6_results.csv
"""
import numpy as np, pandas as pd, sys
from scipy.linalg import eigh

rng = np.random.default_rng(20261204)
BASE = '../../../dados/pof2017/out/pof_uc_categorias_nivel%d.csv.gz'


def load(level, method):
    d = pd.read_csv(BASE % level)
    cats = [c for c in d.columns if c[0] == 'c' and c[1:5].isdigit()]
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    w = d.consumo_total.to_numpy(float)
    S = d[cats].to_numpy(float) / w[:, None]
    lw = np.log(w); ly = np.log(d.renda_total_anual.to_numpy(float))
    ln_n = np.log(d.n_pessoas.clip(lower=1).to_numpy(float))
    pw = d.PESO_FINAL.to_numpy(float)
    mu, sd = lw.mean(), lw.std()
    z = (lw - mu) / sd
    if method == 'cf':
        zy = (ly - ly.mean()) / ly.std()
        F = np.c_[np.ones_like(zy), zy, zy**2, zy**3, ln_n]
        sw = np.sqrt(pw)[:, None]
        b1 = np.linalg.lstsq(F * sw, z[:, None] * sw, rcond=None)[0]
        v = z - (F @ b1).ravel()
        Z = np.c_[np.ones_like(z), z, z**2, z**3, ln_n, v]
        dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2*z, 3*z**2, np.zeros_like(z), np.zeros_like(z)] / sd
    else:
        Z = np.c_[np.ones_like(z), z, z**2, z**3, ln_n]
        dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2*z, 3*z**2, np.zeros_like(z)] / sd
    H = np.zeros_like(S)
    for j in range(S.shape[1]):
        b = S[:, j] > 0
        if b.sum() < 30:
            continue
        sw = np.sqrt(pw[b])[:, None]
        coef = np.linalg.lstsq(Z[b] * sw, S[b, j][:, None] * sw, rcond=None)[0]
        H[b, j] = S[b, j] + (dZ[b] @ coef).ravel()
    H += (1 - H.sum(1))[:, None] * S
    strata = d.ESTRATO_POF.to_numpy()
    return S, H, w, pw / pw.sum(), strata, cats


def market(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    act = (s > 0).any(0)
    s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    G = (s * ww[:, None]).T @ s / k
    xbar = (s * ww[:, None]).mean(0)
    B = np.diag(xbar) - G
    La = s.shape[1]
    # orthonormal basis of the tangent space 1-perp
    Q = np.linalg.qr(np.c_[np.ones(La), np.eye(La)[:, :La-1]])[0][:, 1:]
    cert = np.linalg.eigvalsh(M)[0] > 0
    MT = Q.T @ M @ Q; BT = Q.T @ B @ Q
    bev = np.linalg.eigvalsh(BT)
    if bev[0] <= 1e-12 * max(bev[-1], 1e-300):
        sig = np.inf
    else:
        sig = max(0.0, eigh(-MT, BT, eigvals_only=True)[-1])
    return cert, sig


def draw(p, strata, k, within):
    if not within:
        return rng.choice(len(p), size=k, p=p)
    st = strata[rng.choice(len(p), p=p)]
    pool = np.where(strata == st)[0]
    pp = p[pool] / p[pool].sum()
    return pool[rng.choice(len(pool), size=k, p=pp)]


if __name__ == '__main__':
    rows = []
    for level in [3, 4]:
        for method in ['ols', 'cf']:
            S, H, w, p, strata, cats = load(level, method)
            L = S.shape[1]
            negfrac = ((H < 0) & (S > 0)).sum() / (S > 0).sum()
            print(f'level {level} L={L} {method}: share of buyer cells with negative marginal share = {negfrac:.3f}', flush=True)
            for within in [False, True]:
                for c in [1, 1.5, 2, 3, 5, 8, 12, 20]:
                    k = int(c * L); reps = 200 if k < 1500 else 80
                    res = [market(S, H, w, draw(p, strata, k, within)) for _ in range(reps)]
                    cert = np.mean([r[0] for r in res]); sig = np.array([r[1] for r in res])
                    rows.append((level, L, method, within, c, cert, np.median(sig), np.quantile(sig, 0.9)))
                    print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=['level', 'L', 'method', 'within', 'kL', 'P', 'sig_med', 'sig_q90']).to_csv('e6_results.csv', index=False)
