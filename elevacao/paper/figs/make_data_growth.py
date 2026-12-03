"""(2026-12-03) Refined data for the wealth figure, right panel: k/L at which the fraction of positive
definite Gaussian tangent matrices reaches one half, by L, for three income distributions (rho = 0.8).
Finer bisection (14 steps) and more draws than make_data.py. Output: fig_wealth_growth.csv"""
import numpy as np, pandas as pd, os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
rng = np.random.default_rng(20261207)
RHO = 0.8


def frac_pd(L, k, reps, wd):
    ok = 0
    for _ in range(reps):
        S = rng.standard_normal((L, k)); H = RHO * S + np.sqrt(1 - RHO**2) * rng.standard_normal((L, k))
        w = wd(k)
        M = ((H * w) @ S.T + (S * w) @ H.T) / (2 * k)
        ok += np.linalg.eigvalsh(M)[0] > 0
    return ok / reps


def k50(L, wd, reps):
    lo, hi = 1.0, 12.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if frac_pd(L, int(round(mid * L)), reps, wd) >= 0.5:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


dists = {'Uniform [0.5,1.5]': lambda k: rng.uniform(0.5, 1.5, k),
         'Lognormal, sigma=1': lambda k: np.exp(rng.standard_normal(k)),
         'Pareto, alpha=2.5': lambda k: rng.random(k) ** (-1 / 2.5)}
rows = []
for name, wd in dists.items():
    for L in [25, 50, 100, 200, 400]:
        reps = 200 if L <= 100 else (100 if L == 200 else 60)
        rows.append((name, L, k50(L, wd, reps), reps))
        print(rows[-1], flush=True)
pd.DataFrame(rows, columns=['dist', 'L', 'k50L', 'reps']).to_csv('fig_wealth_growth.csv', index=False)
