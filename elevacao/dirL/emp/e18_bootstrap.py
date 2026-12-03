"""(2026-12-03) Additional checks of the empirical section.

(A) Bootstrap of the full-sample certificate, 132 categories, multiplicative imputations (cubic and spline): resample the
    58,033 units with replacement (survey weights kept), recompute the wealth-weighted income-effect matrix with the
    imputation held fixed, 200 replicas. Reports lambda_min / lambda_max: point value, 5/50/95 percentiles, share negative.
(B) Decomposition of failures for the additive spline imputation (same draws as e15/e17), and margin percentiles with
    more digits for the Table 1 rows.
Outputs: e18_log.txt
"""
import numpy as np, pandas as pd
import e9_full_margin as F
from e13_whitened_margin import draws
from e15_imputations import impute
from e17_ppml_schur import schur_class, impute_ppml

log = []


def say(m):
    print(m, flush=True); log.append(m)


def rel_min(S, H, w, p):
    wt = p * w; wt = wt / wt.sum()
    M = (H * wt[:, None]).T @ S; M = (M + M.T) / 2
    ev = np.linalg.eigvalsh(M)
    return ev[0] / ev[-1]


if __name__ == '__main__':
    for name, form, basis in [('mult', 'mult', 'cubic'), ('mult_rcs', 'mult', 'rcs')]:
        S, H, w, p, cell, _ = impute(6, form, basis)
        rng = np.random.default_rng(20261218)
        b = np.array([rel_min(S[i], H[i], w[i], p[i]) for i in (rng.integers(0, len(p), len(p)) for _ in range(200))])
        say(f'(A) level 6 {name}: lambda_min/lambda_max point {rel_min(S, H, w, p):.2e}; bootstrap 5/50/95 pct '
            f'{np.quantile(b, 0.05):.2e}/{np.quantile(b, 0.5):.2e}/{np.quantile(b, 0.95):.2e}; share negative {np.mean(b < 0):.3f}')
    full = {4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    for lv in [4, 6]:
        imps = {'add_rcs': impute(lv, 'add', 'rcs'), 'additive': impute(lv, 'add', 'cubic'), 'mult': impute(lv, 'mult', 'cubic'),
                'mult_rcs': impute(lv, 'mult', 'rcs')}
        S, _, w, p, cell, _ = imps['additive']; L = S.shape[1]
        Hs = {k: v[1] for k, v in imps.items()}; Hs['ppml'] = impute_ppml(lv)[1]
        rng = np.random.default_rng(20261216 + 10 * lv + 3)
        idxs = list(draws(p, cell, L, full[lv], 3, 300, rng))
        for name, H in Hs.items():
            out = [schur_class(S, H, w, idx) for idx in idxs]
            cls = pd.Series([o[0] for o in out]).value_counts()
            sig = np.array([F.margin_full(S, H, w, idx)[1] for idx in idxs])
            say(f'(B) level {lv} {name}: pass {cls.get("pass", 0)}; common {cls.get("common block fails", 0)}, Schur '
                f'{cls.get("both pass, Schur penalty", 0)}, rare {cls.get("rare block fails", 0)}; indeterminate {sum(o[1] == 0 for o in out)}; '
                f'margin q90 {np.quantile(sig, 0.9):.5f}, max {sig.max():.4f}')
    open('e18_log.txt', 'w').write('\n'.join(log) + '\n')
