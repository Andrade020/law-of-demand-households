"""(2026-12-02) Direct test of the sparse-purchase explanation in the local-market design of e9.

For each sampled market (cell design, active goods):
  - pass/fail of the active-good certificate;
  - number of active goods with 1, 2-3 buyers;
  - whether the full-space certificate (all L goods) could pass at all (every good has a buyer);
  - for failing markets, the share of the squared mass of the eigenvector of the most negative eigenvalue of
    the Schur-complement tangent test (here simply M on active goods) that sits on goods with <= 3 buyers,
    compared with those goods' share of active goods;
  - pass rate after removing goods with <= 3 buyers from the test (a principal submatrix), and two placebos,
    since by Cauchy interlacing removing any goods weakly raises lambda_min: removing the same number of
    randomly chosen other active goods, and removing the next-rarest goods; eigenvector mass after diagonal rescaling.
Output: e12_results.csv, e12_log.txt
"""
import numpy as np, pandas as pd
import e9_full_margin as F

rng = np.random.default_rng(20261211)
rng_pl = np.random.default_rng(777)  # separate stream: placebo draws do not change the sampled markets
F.rng = rng


def one(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    nb_all = (s > 0).sum(0)
    act = nb_all > 0; nb = nb_all[act]
    s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    ev, V = np.linalg.eigh(M)
    passed = ev[0] > 0
    few = nb <= 3
    mass = (V[:, 0] ** 2)[few].sum()
    keep = ~few
    pass_drop = np.linalg.eigvalsh(M[np.ix_(keep, keep)])[0] > 0 if keep.sum() else True
    # placebos (Cauchy interlacing: removing any goods weakly raises lambda_min)
    nf = int(few.sum()); La = len(nb)
    def drop_pass(rm):
        kp = np.ones(La, bool); kp[rm] = False
        return np.linalg.eigvalsh(M[np.ix_(kp, kp)])[0] > 0
    if nf:
        pass_rand = drop_pass(rng_pl.choice(np.where(~few)[0], size=nf, replace=False))
        order = np.argsort(nb, kind='stable'); nxt = [j for j in order if not few[j]][:nf]
        pass_next = drop_pass(np.array(nxt))
    else:
        pass_rand = pass_next = passed
    dg = np.diag(M)
    if (dg > 0).all():   # rescaling to unit diagonal is a congruence only when the diagonal is positive
        d = np.sqrt(dg); Mn = M / np.outer(d, d)
        mass_scaled = (np.linalg.eigh(Mn)[1][:, 0] ** 2)[few].sum()
    else:
        mass_scaled = np.nan
    return dict(pass_rand=pass_rand, pass_next=pass_next, mass_scaled=mass_scaled, passed=passed, n1=(nb == 1).sum(), n23=((nb >= 2) & (nb <= 3)).sum(), nact=len(nb),
                all_bought=bool(act.all()), mass_few=mass, share_few=few.mean(), pass_drop=pass_drop)


if __name__ == '__main__':
    designs = {3: [2, 3], 4: [2, 3, 5, 8], 6: [2, 3]}
    full = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 6: [1, 2, 3]}
    rows, log = [], []
    for level, grid in designs.items():
        S, H, w, p, cell, cats = F.load_all(level)
        L = S.shape[1]
        kmax = int(max(full[level]) * L); sizes = pd.Series(cell).value_counts()
        elig = set(sizes[sizes >= 3 * kmax].index); mask = np.isin(cell, list(elig))
        cw = pd.Series(p[mask]).groupby(cell[mask]).sum(); cells = cw.index.to_numpy(); cprob = (cw / cw.sum()).to_numpy()
        for c in grid:
            k = int(c * L); res = []
            for _ in range(300):
                cc = cells[rng.choice(len(cells), p=cprob)]; pool = np.where(cell == cc)[0]
                idx = pool[rng.choice(len(pool), size=k, replace=False, p=p[pool] / p[pool].sum())]
                res.append(one(S, H, w, idx))
            r = pd.DataFrame(res); r['level'] = level; r['L'] = L; r['kL'] = c; rows.append(r)
            f = r[~r.passed]; ok = r[r.passed]
            msg = (f'level {level} L={L} k/L={c}: pass {r.passed.mean():.3f}; all L goods bought {r.all_bought.mean():.3f}; '
                   f'goods with <=3 buyers: mean {(r.n1 + r.n23).mean():.1f} of {r.nact.mean():.1f} active '
                   f'(passing {(ok.n1 + ok.n23).mean() if len(ok) else np.nan:.1f}, failing {(f.n1 + f.n23).mean() if len(f) else np.nan:.1f}); '
                   f'failing markets: eigvec mass on <=3-buyer goods {f.mass_few.mean() if len(f) else np.nan:.2f} '
                   f'vs their share {f.share_few.mean() if len(f) else np.nan:.2f}; '
                   f'pass after dropping <=3-buyer goods {r.pass_drop.mean():.3f}; placebo: same number of random active goods {r.pass_rand.mean():.3f}, next-rarest goods {r.pass_next.mean():.3f}; '
                   f'diag-rescaled eigvec mass on <=3-buyer goods (failing, positive diagonal, n={f.mass_scaled.notna().sum()}) {f.mass_scaled.mean() if len(f) else np.nan:.2f}')
            print(msg, flush=True); log.append(msg)
            # logit-free association: pass rate by tercile of number of few-buyer goods
            r['few'] = r.n1 + r.n23
            q = r.groupby(pd.qcut(r.few, 3, duplicates='drop'), observed=True).passed.agg(['mean', 'size'])
            log.append('   pass by count of <=3-buyer goods: ' + '; '.join(f'{i}: {m:.2f} (n={n})' for i, (m, n) in q.iterrows()))
            print(log[-1], flush=True)
    pd.concat(rows).to_csv('e12_results.csv', index=False)
    open('e12_log.txt', 'w').write('\n'.join(log) + '\n')
