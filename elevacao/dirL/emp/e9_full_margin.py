"""(2026-12-03) Empirical section: full-space margin and Figure 4.

Full-space margin: sigma*(B) = inf{sigma >= 0 : M + sigma B > 0} on the active goods, with the CES
substitution metric B = diag(xbar) - G (B annihilates the price vector). Since 1'M1 > 0, the full-space
condition is the Schur complement on the tangent space:  M_T - m m'/alpha + sigma B_T > 0, where alpha
and m are the radial entry and cross block of M in an orthonormal basis with first vector 1/sqrt(L).

Local markets: households drawn without replacement within one UF x urban/rural cell. For each level the
set of eligible cells is FIXED across market sizes: cells with at least 3 * k_max units, so every market
uses at most a third of its cell. Cells chosen with probability proportional to population weight.

Sensitivity of the imputation: (a) share of buyer cells with negative marginal shares and range of
imputed income elasticities; (b) household-level noise in Engel slopes: h_ij -> h_ij + tau * s_ij * e_ij,
e_ij ~ N(0,1), re-centred so that 1'h = 1 (adds heterogeneity in income elasticities of sd tau);
(c) homothetic marginal shares on the 12 least purchased categories.
Output: e9_results.csv, e9_imputation.txt
"""
import numpy as np, pandas as pd
from scipy.linalg import eigh
import e6_revision as E

rng = np.random.default_rng(20261208)
E.rng = rng


def load_all(level):
    S, H, w, p, strata, cats = E.load(level, 'cf')
    d = pd.read_csv(E.BASE % level, usecols=['UF', 'TIPO_SITUACAO_REG', 'consumo_total', 'renda_total_anual'])
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    cell = (d.UF.astype(int) * 10 + d.TIPO_SITUACAO_REG.astype(int)).to_numpy()
    return S, H, w, p, cell, cats


INDET = []   # markets in the indeterminacy band (audit only)


def margin_full(S, H, w, idx):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    act = (s > 0).any(0); s = s[:, act]; h = h[:, act]; La = s.shape[1]
    if La == 1:   # a single active good: the tangent block is empty and the price direction is positive
        return True, 0.0
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    G = (s * ww[:, None]).T @ s / k
    B = np.diag((s * ww[:, None]).mean(0)) - G
    Q = np.linalg.qr(np.c_[np.ones(La), np.eye(La)[:, :La - 1]])[0]  # first column ~ 1/sqrt(La)
    Mq = Q.T @ M @ Q; Bq = Q.T @ B @ Q
    alpha = Mq[0, 0]; m = Mq[1:, 0]
    MS = Mq[1:, 1:] - np.outer(m, m) / alpha
    BT = Bq[1:, 1:]
    cert = (alpha > 0) and (np.linalg.eigvalsh(MS)[0] > 0)
    # (2026-12-03) audit of the indeterminacy rule stated in the paper: record markets whose smallest eigenvalue of the
    # full matrix is within 1e-10 of zero relative to the largest (the certificate above uses the raw sign)
    evM = np.linalg.eigvalsh(M)
    if abs(evM[0]) <= 1e-10 * abs(evM[-1]):
        INDET.append(1)
    if cert:
        return cert, 0.0
    bev, V = np.linalg.eigh(BT)
    ker = bev <= 1e-12 * max(bev[-1], 1e-300)
    if not ker.any():
        return cert, max(0.0, eigh(-MS, BT, eigvals_only=True)[-1])
    # singular tangent pattern (e.g. a disconnected purchase graph): a finite margin requires the Schur complement to be
    # positive definite on the kernel of the pattern; eliminate the kernel and solve on the range (Section 5)
    V0 = V[:, ker]; V1 = V[:, ~ker]
    K0 = V0.T @ MS @ V0
    if np.linalg.eigvalsh(K0)[0] <= 0:
        return cert, np.inf
    C = V0.T @ MS @ V1
    R = V1.T @ MS @ V1 - C.T @ np.linalg.solve(K0, C)
    return cert, max(0.0, eigh(-R, np.diag(bev[~ker]), eigvals_only=True)[-1])


def run(level, H_use, S, w, p, cell, grid, reps, tag):
    L = S.shape[1]
    kmax = int(max(grid) * L)
    sizes = pd.Series(cell).value_counts()
    elig = set(sizes[sizes >= 3 * kmax].index)
    mask = np.isin(cell, list(elig))
    cw = pd.Series(p[mask]).groupby(cell[mask]).sum()
    cells = cw.index.to_numpy(); cprob = (cw / cw.sum()).to_numpy()
    rows = []
    for c in grid:
        k = int(c * L); res = []
        for _ in range(reps):
            cc = cells[rng.choice(len(cells), p=cprob)]
            pool = np.where(cell == cc)[0]
            idx = pool[rng.choice(len(pool), size=k, replace=False, p=p[pool] / p[pool].sum())]
            res.append(margin_full(S, H_use, w, idx))
        cert = np.array([r[0] for r in res], float); sig = np.array([r[1] for r in res])
        rows.append(dict(level=level, L=L, tag=tag, kL=c, k=k, ncells=len(cells), reps=reps,
                         P=cert.mean(), P_se=cert.std(ddof=1) / np.sqrt(reps),
                         sig_med=np.median(sig), sig_q90=np.quantile(sig, 0.9), sig_max=sig.max()))
        print(rows[-1], 'indeterminate so far', len(INDET), flush=True)
    return rows


if __name__ == '__main__':
    out = []; log = []
    designs = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 5: [1, 2, 3, 5], 6: [1, 2, 3]}
    for level, grid in designs.items():
        S, H, w, p, cell, cats = load_all(level)
        buy = S > 0
        eta = np.where(buy, H / np.where(buy, S, 1), np.nan)
        log.append(f'level {level} L={S.shape[1]}: negative marginal share among buyer cells = '
                   f'{((H < 0) & buy).sum() / buy.sum():.3f}; imputed income elasticity 1st/50th/99th pct = '
                   f'{np.nanpercentile(eta, 1):.2f}/{np.nanpercentile(eta, 50):.2f}/{np.nanpercentile(eta, 99):.2f}, '
                   f'min {np.nanmin(eta):.2f}')
        print(log[-1], flush=True)
        out += run(level, H, S, w, p, cell, grid, 200, 'baseline')
        if level in (3, 4):
            for tau in (0.5, 1.0):
                Hn = H + tau * S * rng.standard_normal(S.shape)
                Hn += (1 - Hn.sum(1))[:, None] * S
                out += run(level, Hn, S, w, p, cell, grid, 200, f'noise{tau}')
        if level == 4:
            freq = (p[:, None] * (S > 0)).sum(0); rare = np.argsort(freq)[:12]
            H2 = H.copy(); H2[:, rare] = S[:, rare]; H2 += (1 - H2.sum(1))[:, None] * S
            out += run(level, H2, S, w, p, cell, grid, 200, 'homothetic_rare12')
    pd.DataFrame(out).to_csv('e9_results.csv', index=False)
    open('e9_imputation.txt', 'w').write('\n'.join(log) + '\n')
