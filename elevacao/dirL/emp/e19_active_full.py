"""(2026-12-03) Active goods versus all goods in the paired draws of Table 1 (k/L = 3, 300 markets per level).

For each level: share of markets in which every category has a buyer (coverage), mean and range of the number of active
goods, pass rate of the certificate on the active goods and on all L goods (all-goods pass = coverage and active pass),
for the additive, multiplicative, PPML imputations, and a homothetic comparator with h = s for every buyer (pass iff the
active shares span the active goods).
Outputs: e19_log.txt
"""
import numpy as np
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
    return classify(M) == 1, classify(M) == 0


if __name__ == '__main__':
    full = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    for lv in [3, 4, 6]:
        S, Ha, w, p, cell, _ = impute(lv, 'add', 'cubic'); L = S.shape[1]
        Hs = {'additive': Ha, 'mult': impute(lv, 'mult', 'cubic')[1], 'ppml': impute_ppml(lv)[1], 'homothetic h=s': S}
        rng = np.random.default_rng(20261216 + 10 * lv + 3)    # same draws as e15 part B and e17
        idxs = list(draws(p, cell, L, full[lv], 3, 300, rng))
        nact = np.array([((S[idx] > 0).sum(0) > 0).sum() for idx in idxs])
        cov = nact == L
        say(f'level {lv} L={L} k={3 * L}: coverage {cov.mean():.3f}; active goods mean {nact.mean():.1f}, min {nact.min()}, max {nact.max()}')
        for name, H in Hs.items():
            res = [cert_active(S, H, w, idx) for idx in idxs]
            ok = np.array([r[0] for r in res]); ind = np.array([r[1] for r in res])
            say(f'   {name}: active pass {ok.mean():.3f}; all-goods pass {(ok & cov).mean():.3f}; '
                f'numerically indeterminate (counted as failures) {ind.sum()}')
    open('e19_log.txt', 'w').write('\n'.join(log) + '\n')
