"""(2026-12-02) Additional checks of the empirical section.

(A) Population certificate: full-sample (58,033 units, survey weights) income-effect matrix at each level.
    Reports lambda_min of the centred block C on the tangent space (Proposition means), the mean penalty
    (ybar-xbar)' C^{-1} (ybar-xbar) (certificate needs < 4), and whether M is PD.
(B) Does a Gaussian model predict the pass rates?  Fit the weighted mean and covariance of
    (sqrt(w) s, sqrt(w) h) on the full sample, draw k iid Gaussian households and test M > 0.
    Compare with iid national resampling of actual households at the same k (isolates the Gaussian
    approximation from geography) and with a centred Gaussian (means set to the population mean of the
    radial part only, i.e. tangent means removed).
(C) Extensive margin in the Engel imputation: buyers' marginal shares include the slope of the purchase
    probability, h = s + d m/d ln x + (d ln pi / d ln x) s, with pi from a weighted logit on the same
    control-function regressors. Run the local-market design of e9.
(D) Composition of cells: 11 categories restricted to the 14 cells eligible at 59 categories.
Outputs: e10_results.csv, e10_population.txt
"""
import numpy as np, pandas as pd
import e6_revision as E
import e9_full_margin as F

rng = np.random.default_rng(20261209)
E.rng = rng; F.rng = rng


TOL = 1e-10   # |lambda_min| / lambda_max below TOL: numerically indeterminate, not counted as a pass


def classify(M):
    """+1 clear pass, 0 numerically indeterminate, -1 clear fail."""
    ev = np.linalg.eigvalsh((M + M.T) / 2)
    if abs(ev[0]) <= TOL * abs(ev[-1]):
        return 0
    return 1 if ev[0] > 0 else -1


def cert_full(a, b):
    """a, b: k x L arrays of sqrt(w) s and sqrt(w) h. Full-space PD test of sym(b'a).
    (2026-12-02 fix) A good with no buyer gives a zero row and column, so the test on all L goods fails
    exactly; it is no longer decided by the rounding sign of a zero eigenvalue."""
    if not (a != 0).any(0).all():
        return False
    return classify(b.T @ a) == 1


def cert_detail(a, b):
    """coverage, all-goods result (coverage required), active-goods result; results in {+1, 0, -1}."""
    act = (a != 0).any(0); cover = bool(act.all())
    r_act = classify(b[:, act].T @ a[:, act])
    return cover, (r_act if cover else -1), r_act


def population(S, H, w, p):
    L = S.shape[1]
    wt = p * w; wt = wt / wt.sum()          # wealth-share weights omega_i
    Q = np.linalg.qr(np.c_[np.ones(L), np.eye(L)[:, :L - 1]])[0][:, 1:]
    x = S @ Q; y = H @ Q                       # tangent coordinates
    xb = wt @ x; yb = wt @ y
    Cm = ((y - yb) * wt[:, None]).T @ (x - xb); Cm = (Cm + Cm.T) / 2
    ev = np.linalg.eigvalsh(Cm)
    M = ((H * wt[:, None]).T @ S); M = (M + M.T) / 2
    pen = (yb - xb) @ np.linalg.solve(Cm, yb - xb) if ev[0] > 0 else np.nan
    return ev[0], ev[0] / ev[-1], pen, np.linalg.eigvalsh(M)[0]


def population_detail(S, H, w, p):
    """(2026-12-02) Coverage-aware population certificate: coverage, all-goods result (fails if some good
    has no buyer), active-goods result, with the indeterminacy rule of classify()."""
    act = (S > 0).any(0); cover = bool(act.all())
    wt = p * w; wt = wt / wt.sum()
    M = (H[:, act] * wt[:, None]).T @ S[:, act]
    r_act = classify(M)
    return cover, (r_act if cover else -1), r_act


def gaussian_vs_resample(S, H, w, p, grid, reps):
    L = S.shape[1]
    A = np.sqrt(w)[:, None] * S; B = np.sqrt(w)[:, None] * H
    Z = np.c_[A, B]
    mu = p @ Z
    Zc = Z - mu
    Sig = (Zc * p[:, None]).T @ Zc
    ev, V = np.linalg.eigh(Sig); ev = np.clip(ev, 0, None)
    R = V * np.sqrt(ev)
    # centred version: remove tangent means, keep radial means (1'a, 1'b components)
    P1 = np.ones((L, L)) / L
    mu_c = np.r_[P1 @ mu[:L], P1 @ mu[L:]]
    rows = []
    for c in grid:
        k = int(c * L); g = gc = r = 0; det = []
        for _ in range(reps):
            z = mu + rng.standard_normal((k, 2 * L)) @ R.T
            g += cert_full(z[:, :L], z[:, L:])
            zc = z - mu + mu_c
            gc += cert_full(zc[:, :L], zc[:, L:])
            idx = rng.choice(len(p), size=k, p=p)
            r += cert_full(A[idx], B[idx])
            det.append(cert_detail(A[idx], B[idx]))
        det = np.array(det, float)
        rows.append(dict(L=L, kL=c, P_resample=r / reps, P_gauss=g / reps, P_gauss_centred=gc / reps,
                         cover=det[:, 0].mean(), P_all_clear=(det[:, 1] == 1).mean(),
                         P_active_clear=(det[:, 2] == 1).mean(), n_active_indet=int((det[:, 2] == 0).sum())))
        print(rows[-1], flush=True)
    return rows


def load_extensive(level):
    """Control-function imputation with an extensive-margin term for buyers."""
    d = pd.read_csv(E.BASE % level)
    cats = [c for c in d.columns if c[0] == 'c' and c[1:5].isdigit()]
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    w = d.consumo_total.to_numpy(float); S = d[cats].to_numpy(float) / w[:, None]
    lw = np.log(w); ly = np.log(d.renda_total_anual.to_numpy(float))
    ln_n = np.log(d.n_pessoas.clip(lower=1).to_numpy(float)); pw = d.PESO_FINAL.to_numpy(float)
    sd = lw.std(); z = (lw - lw.mean()) / sd; zy = (ly - ly.mean()) / ly.std()
    Fm = np.c_[np.ones_like(zy), zy, zy**2, zy**3, ln_n]; sw = np.sqrt(pw)[:, None]
    v = z - (Fm @ np.linalg.lstsq(Fm * sw, z[:, None] * sw, rcond=None)[0]).ravel()
    Z = np.c_[np.ones_like(z), z, z**2, z**3, ln_n, v]
    dZ = np.c_[np.zeros_like(z), np.ones_like(z), 2*z, 3*z**2, np.zeros_like(z), np.zeros_like(z)] / sd
    pwn = pw / pw.mean()
    H = np.zeros_like(S)
    for j in range(S.shape[1]):
        b = S[:, j] > 0
        if b.sum() < 30:
            continue
        coef = np.linalg.lstsq(Z[b] * sw[b], S[b, j][:, None] * sw[b], rcond=None)[0]
        # weighted logit for the purchase probability (Newton)
        yb = b.astype(float); beta = np.zeros(Z.shape[1])
        for _ in range(25):
            eta = np.clip(Z @ beta, -30, 30); pi = 1 / (1 + np.exp(-eta))
            g = Z.T @ (pwn * (yb - pi)); Hs = (Z * (pwn * pi * (1 - pi))[:, None]).T @ Z
            step = np.linalg.solve(Hs + 1e-8 * np.eye(len(beta)), g); beta += step
            if np.abs(step).max() < 1e-9:
                break
        pi = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        dlogpi = (1 - pi) * (dZ @ beta)       # d ln pi / d ln x
        H[b, j] = S[b, j] + (dZ[b] @ coef).ravel() + dlogpi[b] * S[b, j]
    H += (1 - H.sum(1))[:, None] * S
    return S, H


def run_cells(level, H_use, S, w, p, cell, cells_fixed, grid, reps, tag):
    L = S.shape[1]; mask = np.isin(cell, list(cells_fixed))
    cw = pd.Series(p[mask]).groupby(cell[mask]).sum()
    cells = cw.index.to_numpy(); cprob = (cw / cw.sum()).to_numpy(); rows = []
    for c in grid:
        k = int(c * L); res = []
        for _ in range(reps):
            cc = cells[rng.choice(len(cells), p=cprob)]; pool = np.where(cell == cc)[0]
            idx = pool[rng.choice(len(pool), size=k, replace=False, p=p[pool] / p[pool].sum())]
            res.append(F.margin_full(S, H_use, w, idx))
        cert = np.array([r[0] for r in res], float); sig = np.array([r[1] for r in res])
        rows.append(dict(level=level, L=L, tag=tag, kL=c, k=k, ncells=len(cells), reps=reps, P=cert.mean(),
                         sig_med=np.median(sig), sig_q90=np.quantile(sig, 0.9), sig_max=sig.max()))
        print(rows[-1], flush=True)
    return rows


if __name__ == '__main__':
    import sys
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    designs = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 5: [1, 2, 3, 5], 6: [1, 2, 3]}
    out, log, gv = [], [], []
    for level, grid in designs.items():
        S, H, w, p, cell, cats = F.load_all(level)
        if part in ('all', 'A'):
            lam, rel, pen, mmin = population(S, H, w, p)
            log.append(f'level {level} L={S.shape[1]}: lambda_min(C)={lam:.3e} (relative {rel:.3e}), '
                       f'mean penalty={pen:.3f} (needs <4), lambda_min(M)={mmin:.3e}, population PD={mmin > 0}')
            print(log[-1], flush=True)
        if part in ('all', 'B'):
            gv += [dict(level=level, **r) for r in gaussian_vs_resample(S, H, w, p, grid, 200)]
        if part in ('all', 'C') and level in (3, 4, 6):
            S2, H2 = load_extensive(level)
            buy = S2 > 0
            log.append(f'level {level} extensive: negative marginal share among buyers = '
                       f'{((H2 < 0) & buy).sum() / buy.sum():.3f}')
            print(log[-1], flush=True)
            L = S.shape[1]; kmax = int(max(grid) * L); sizes = pd.Series(cell).value_counts()
            out += run_cells(level, H2, S2, w, p, cell, set(sizes[sizes >= 3 * kmax].index), grid, 200, 'extensive')
        if part in ('all', 'D') and level == 3:
            sizes = pd.Series(cell).value_counts()
            cells59 = set(sizes[sizes >= 3 * int(8 * 59)].index)
            out += run_cells(level, H, S, w, p, cell, cells59, grid, 200, 'cells_of_L59')
    tag = part
    if out:
        pd.DataFrame(out).to_csv(f'e10_results_{tag}.csv', index=False)
    if gv:
        pd.DataFrame(gv).to_csv(f'e10_gauss_{tag}.csv', index=False)
    if log:
        open(f'e10_population_{tag}.txt', 'w').write('\n'.join(log) + '\n')
