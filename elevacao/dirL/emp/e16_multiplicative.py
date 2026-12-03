"""(2026-12-02) Multiplicative Engel imputation in the design of Figure 4 (e9).

Imputations from e15_imputations.impute: 'mult' (log share among buyers on the cubic in log expenditure, h = s(1 + d ln s/d ln x))
and 'mult_rcs' (same with a restricted cubic spline, linear tails). Same first stage, cells, eligibility rule, 200 markets per
point and margin as e9. Also: full-sample population certificate and mean penalty (as e10 A) and the coverage-aware population
certificate by eligible cell (as e15 A) under the multiplicative imputations.
Outputs: e16_results.csv (same columns as e9_results.csv), e16_log.txt
"""
import numpy as np, pandas as pd
import e9_full_margin as F
from e10_population_tests import population, population_detail
from e15_imputations import impute

F.rng = np.random.default_rng(20261217)
log = []


def say(m):
    print(m, flush=True); log.append(m)


if __name__ == '__main__':
    designs = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 5: [1, 2, 3, 5], 6: [1, 2, 3]}
    out = []
    for level, grid in designs.items():
        for tag, basis in [('mult', 'cubic'), ('mult_rcs', 'rcs')]:
            S, H, w, p, cell, _ = impute(level, 'mult', basis); L = S.shape[1]
            lam, rel, pen, mmin = population(S, H, w, p)
            say(f'level {level} L={L} {tag}: full-sample lambda_min(M)={mmin:.3e}, PD={mmin > 0}, mean penalty={pen:.3f}')
            kmax = int(max(grid) * L); sizes = pd.Series(cell).value_counts()
            elig = sizes[sizes >= 3 * kmax].index
            if level != 5:
                r = np.array([population_detail(S[cell == c], H[cell == c], w[cell == c], p[cell == c]) for c in elig], float)
                say(f'level {level} {tag}: {len(elig)} cells; all goods bought in {int(r[:, 0].sum())}; all-goods certificate '
                    f'{int((r[:, 1] == 1).sum())}; active-goods certificate {int((r[:, 2] == 1).sum())} (indeterminate {int((r[:, 2] == 0).sum())})')
            out += F.run(level, H, S, w, p, cell, grid, 200, tag)
            del S, H
    pd.DataFrame(out).to_csv('e16_results.csv', index=False)
    open('e16_log.txt', 'w').write('\n'.join(log) + '\n')
