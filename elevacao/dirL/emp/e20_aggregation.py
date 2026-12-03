"""(2026-12-03) Aggregation, margins and canonical correlations.

(A) The POF classification is nested: each of the 132 categories lies in one of the 59. In the 300 markets of Table 1 with
    132 categories (k = 396), compare the certificate on the bought categories (i) with 132 categories, (ii) after
    aggregating the same imputed shares and marginal shares exactly to 59 categories (M_59 = T M_132 T'), and (iii) with
    the marginal shares imputed directly at 59 categories, for the same households.
(B) Margin distribution in the Table 1 markets (59 and 132 categories): 90th percentile among markets that fail the
    certificate, and 90th percentile across markets of the largest margin over the five imputations.
(C) Canonical correlations between the tangent projections of s and h on the full sample (income weights times survey
    weights), the empirical counterpart of rho in Assumption 1.
Outputs: e20_log.txt
"""
import numpy as np
import e9_full_margin as F
from e10_population_tests import classify
from e13_whitened_margin import draws
from e15_imputations import impute
from e17_ppml_schur import impute_ppml

log = []


def say(m):
    print(m, flush=True); log.append(m)


def cert_active(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    act = (s > 0).sum(0) > 0
    s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    return classify(M) == 1


def nesting(S6, S4):
    T = np.zeros((S4.shape[1], S6.shape[1]))
    for j in range(S6.shape[1]):
        i = [i for i in range(S4.shape[1]) if np.all(S6[:, j] <= S4[:, i] + 1e-9)][0]
        T[i, j] = 1
    assert np.abs(S6 @ T.T - S4).max() < 1e-9
    return T


def imps(lv):
    out = {'additive': impute(lv, 'add', 'cubic'), 'add_rcs': impute(lv, 'add', 'rcs'), 'mult': impute(lv, 'mult', 'cubic'),
           'mult_rcs': impute(lv, 'mult', 'rcs')}
    S, _, w, p, cell, _ = out['additive']
    H = {k: v[1] for k, v in out.items()}; H['ppml'] = impute_ppml(lv)[1]
    return S, H, w, p, cell


def canon(S, H, w, p):
    wt = p * w; wt = wt / wt.sum(); L = S.shape[1]
    Q = np.linalg.qr(np.eye(L) - 1.0 / L)[0][:, :L - 1]          # orthonormal basis of the tangent space
    x = S @ Q; y = H @ Q
    x = x - wt @ x; y = y - wt @ y
    Cx = (x * wt[:, None]).T @ x; Cy = (y * wt[:, None]).T @ y; Cxy = (x * wt[:, None]).T @ y

    def isqrt(C):
        e, V = np.linalg.eigh(C); return V @ np.diag(e ** -0.5) @ V.T
    return np.linalg.svd(isqrt(Cx) @ Cxy @ isqrt(Cy), compute_uv=False)


if __name__ == '__main__':
    full = {4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    S6, H6, w, p, cell = imps(6); S4, H4, w4, _, _ = imps(4)
    assert np.allclose(w, w4)
    T = nesting(S6, S4)
    rng = np.random.default_rng(20261216 + 10 * 6 + 3)
    idx6 = list(draws(p, cell, S6.shape[1], full[6], 3, 300, rng))
    for name in ['additive', 'mult', 'ppml']:
        fine = np.array([cert_active(S6, H6[name], w, i) for i in idx6])
        agg = np.array([cert_active(S4, H6[name] @ T.T, w, i) for i in idx6])
        re = np.array([cert_active(S4, H4[name], w, i) for i in idx6])
        say(f'(A) {name}: 132 categories {fine.sum()}/300; aggregated exactly to 59 {agg.sum()}/300; reimputed at 59 {re.sum()}/300; '
            f'markets classified differently by aggregation and reimputation {(agg != re).sum()}; passes at 132 that fail after aggregation {(fine & ~agg).sum()}')
    for lv, (S, H) in {4: (S4, H4), 6: (S6, H6)}.items():
        rng = np.random.default_rng(20261216 + 10 * lv + 3)
        idx = idx6 if lv == 6 else list(draws(p, cell, S.shape[1], full[lv], 3, 300, rng))
        sig = {n: np.array([F.margin_full(S, Hn, w, i)[1] for i in idx]) for n, Hn in H.items()}
        for n, s in sig.items():
            f = s[s > 0]
            say(f'(B) level {lv} {n}: q90 all {np.quantile(s, 0.9):.5f}; failing {len(f)}, q50/q90 among failing '
                f'{np.quantile(f, 0.5):.5f}/{np.quantile(f, 0.9):.5f}' if len(f) else f'(B) level {lv} {n}: no failures')
        mx = np.max(np.vstack(list(sig.values())), axis=0)
        say(f'(B) level {lv} max over imputations: q50 {np.quantile(mx, 0.5):.5f}, q90 {np.quantile(mx, 0.9):.5f}, max {mx.max():.4f}')
    for lv in [3, 4, 6]:
        S, H, w_, p_, _ = (imps(lv) if lv == 3 else ((S4, H4, w, p, None) if lv == 4 else (S6, H6, w, p, None)))
        for n in ['additive', 'mult', 'ppml']:
            c = canon(S, H[n], w_, p_)
            say(f'(C) level {lv} {n}: canonical correlations min/q25/median/q75/max '
                f'{c.min():.3f}/{np.quantile(c, 0.25):.3f}/{np.median(c):.3f}/{np.quantile(c, 0.75):.3f}/{c.max():.3f}')
    open('e20_log.txt', 'w').write('\n'.join(log) + '\n')
