"""(2026-12-02) Additional checks of the empirical section.

(A) Whitened population margin of Theorem orderL: lambda = lambda_min(E sym[(X+G)X']), with
    X = sqrt(r) (1, Omega^{-1/2}(Ps-m)), G = sqrt(r) (0, Omega^{-1/2}(h-s)), r = w/E w, survey weights.
    Also the raw conditioning ratio of the centred block reported before.
(B) A separate run of markets with its own seed (not the markets of e12), k/L = 3: for failing markets,
    - share with a nonpositive diagonal entry of M (a single good fails on its own), and the buyer count of
      such goods;
    - eigenvector mass on goods with <= 3 buyers, unscaled and after unit-diagonal rescaling restricted to
      matrices with positive diagonal;
    - decomposition by Proposition means: centred block C PD but full test fails (means decisive) vs C not PD.
(C) Homothetic sensitivity with paired draws, 59 categories: baseline; published intervention (h=s on the 12
    least purchased, residual allocated in proportion to s over all goods); constrained version (h=s kept
    exactly, residual allocated over the other goods only). Count numerically indeterminate draws
    (|lambda_min| / lambda_max < 1e-10).
Outputs: e13_log.txt
"""
import numpy as np, pandas as pd
import e9_full_margin as F

log = []


def say(m):
    print(m, flush=True); log.append(m)


def whitened_margin(S, H, w, p):
    L = S.shape[1]
    Q = np.linalg.qr(np.c_[np.ones(L), np.eye(L)[:, :L - 1]])[0][:, 1:]
    r = w / (p @ w)
    x = S @ Q; g = (H - S) @ Q
    m = p @ (r[:, None] * x)
    xc = x - m
    Om = (xc * (p * r)[:, None]).T @ xc
    ev, V = np.linalg.eigh(Om)
    Wi = V @ np.diag(ev ** -0.5) @ V.T
    X = np.sqrt(r)[:, None] * np.c_[np.ones(len(r)), xc @ Wi]
    G = np.sqrt(r)[:, None] * np.c_[np.zeros(len(r)), g @ Wi]
    A = ((X + G) * p[:, None]).T @ X
    A = (A + A.T) / 2
    return np.linalg.eigvalsh(A)[0], ev[0] / ev[-1]


def market_diag(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    nb = (s > 0).sum(0); act = nb > 0; nb = nb[act]; s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    ev, V = np.linalg.eigh(M)
    few = nb <= 3
    out = dict(passed=ev[0] > 0, mass=(V[:, 0] ** 2)[few].sum(), share=few.mean())
    dg = np.diag(M)
    out['nonpos'] = (dg <= 0).any()
    out['nonpos_few'] = bool((few & (dg <= 0)).any())
    out['nonpos_nb'] = nb[dg <= 0].tolist()
    if (dg > 0).all():
        d = np.sqrt(dg); Mn = M / np.outer(d, d)
        out['mass_scaled'] = (np.linalg.eigh(Mn)[1][:, 0] ** 2)[few].sum()
    else:
        out['mass_scaled'] = np.nan
    # Proposition means: wealth-share weights, tangent coordinates
    L = s.shape[1]
    Q = np.linalg.qr(np.c_[np.ones(L), np.eye(L)[:, :L - 1]])[0][:, 1:]
    om = ww / ww.sum(); x = s @ Q; y = h @ Q
    xb = om @ x; yb = om @ y
    C = ((y - yb) * om[:, None]).T @ (x - xb); C = (C + C.T) / 2
    out['C_pd'] = np.linalg.eigvalsh(C)[0] > 0
    return out


def cert(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    act = (s > 0).any(0); s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    ev = np.linalg.eigvalsh(M)
    return ev[0] > 0, abs(ev[0]) / ev[-1] < 1e-10


def draws(p, cell, L, grid, c, reps, rng):
    kmax = int(max(grid) * L); sizes = pd.Series(cell).value_counts()
    elig = set(sizes[sizes >= 3 * kmax].index); mask = np.isin(cell, list(elig))
    cw = pd.Series(p[mask]).groupby(cell[mask]).sum(); cells = cw.index.to_numpy(); cprob = (cw / cw.sum()).to_numpy()
    k = int(c * L)
    for _ in range(reps):
        cc = cells[rng.choice(len(cells), p=cprob)]; pool = np.where(cell == cc)[0]
        yield pool[rng.choice(len(pool), size=k, replace=False, p=p[pool] / p[pool].sum())]


if __name__ == '__main__':
    full = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 5: [1, 2, 3, 5], 6: [1, 2, 3]}
    data = {lv: F.load_all(lv) for lv in [3, 4, 5, 6]}
    for lv, (S, H, w, p, cell, cats) in data.items():
        lam, cond = whitened_margin(S, H, w, p)
        say(f'(A) level {lv} L={S.shape[1]}: whitened margin lambda={lam:.3f}; raw conditioning of share covariance '
            f'{cond:.2e}')
    for lv in [3, 4, 6]:
        S, H, w, p, cell, cats = data[lv]; L = S.shape[1]
        rng = np.random.default_rng(20261213)
        res = pd.DataFrame([market_diag(S, H, w, idx) for idx in draws(p, cell, L, full[lv], 3, 300, rng)])
        f = res[~res.passed]
        nb = [b for lst in f.nonpos_nb for b in lst]
        say(f'(B) level {lv} k/L=3: pass {res.passed.mean():.3f}; failing {len(f)}; with a nonpositive diagonal '
            f'{f.nonpos.mean():.2f} (on a <=3-buyer good {f.nonpos_few.mean():.2f}; median buyers of such goods '
            f'{np.median(nb) if nb else np.nan}); eigvec mass on <=3-buyer goods unscaled {f.mass.mean():.2f} vs share '
            f'{f.share.mean():.2f}; rescaled (positive-diagonal failures, n={f.mass_scaled.notna().sum()}) '
            f'{f.mass_scaled.mean():.2f}; C PD but full test fails {int((f.C_pd).sum())}/{len(f)}')
    # (C)
    S, H, w, p, cell, cats = data[4]; L = S.shape[1]
    freq = (p[:, None] * (S > 0)).sum(0); rare = np.argsort(freq)[:12]
    Hp = H.copy(); Hp[:, rare] = S[:, rare]; Hp += (1 - Hp.sum(1))[:, None] * S
    Hc = H.copy(); Hc[:, rare] = S[:, rare]
    oth = np.setdiff1d(np.arange(L), rare); so = S[:, oth]; den = so.sum(1)
    resid = 1 - Hc.sum(1)
    Hc[:, oth] += np.where(den[:, None] > 0, resid[:, None] * so / np.where(den > 0, den, 1)[:, None], 0)
    assert np.allclose(Hc[:, rare], S[:, rare]) and np.allclose(Hc.sum(1), 1)
    for c in [3, 5]:
        rng = np.random.default_rng(20261214 + c)
        out = np.array([[*cert(S, H, w, idx), *cert(S, Hp, w, idx), *cert(S, Hc, w, idx)]
                        for idx in draws(p, cell, L, full[4], c, 300, rng)], float)
        say(f'(C) level 4 k/L={c} paired 300 draws: baseline {out[:, 0].mean():.3f}, published homothetic '
            f'{out[:, 2].mean():.3f}, constrained homothetic {out[:, 4].mean():.3f}; numerically indeterminate '
            f'(|lmin|/lmax<1e-10) {int(out[:, 1].sum())}/{int(out[:, 3].sum())}/{int(out[:, 5].sum())}')
    open('e13_log.txt', 'w').write('\n'.join(log) + '\n')
