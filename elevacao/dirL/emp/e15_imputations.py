"""(2026-12-02) Additional checks of the empirical section.

(A) Population certificate by eligible cell with an exact coverage check: a good that no sampled unit of the
    cell buys gives a zero row and column, so the test on all L goods fails exactly (the earlier e11 count
    let the rounding sign of that zero eigenvalue decide). Reports coverage, the all-goods result and the
    active-goods result, with |lambda_min|/lambda_max < 1e-10 treated as indeterminate.
(B) Alternative Engel imputations, same first stage (control function), paired draws of the cell design:
      base      additive share model, cubic in log expenditure (the paper's baseline, e6);
      add_rcs   additive share model, restricted cubic spline in log expenditure (linear tails);
      mult      multiplicative model: log share among buyers on the cubic, h = s (1 + d ln s / d ln x),
                so the derivative scales with the share;
      mult_rcs  multiplicative model with the restricted cubic spline.
    Categories with fewer than 30 national buyers get h = 0 before the adding-up step, as in e6.
    For each: negative marginal shares among buyers, elasticity percentiles, pass rate on active goods,
    90th percentile of the margin, and for failing markets the e12/e13 diagnostics (nonpositive diagonal on
    a good with <= 3 buyers, eigenvector mass on such goods, removal of such goods against two placebos).
(C) Empirical sub-Gaussian norm of v'G along coordinate and random directions (G of Theorem orderL, survey
    weights), relative to the standard deviation along the same direction (Gaussian value sqrt(8/3)).
(D) Number of categories with fewer than 30 national buyers at each level.
Outputs: e15_log.txt
"""
import numpy as np, pandas as pd
import e6_revision as E
import e9_full_margin as F
from e10_population_tests import classify, population_detail
from e13_whitened_margin import draws

TOL = 1e-10
log = []


def say(m):
    print(m, flush=True); log.append(m)


def rcs(z, knots):
    """Restricted cubic spline basis (linear beyond the boundary knots) and its derivative in z."""
    t = knots; K = len(t); den = t[-1] - t[-2]
    cols, dcols = [z], [np.ones_like(z)]
    p3 = lambda u: np.clip(u, 0, None) ** 3
    p2 = lambda u: np.clip(u, 0, None) ** 2
    for j in range(K - 2):
        a = (t[-1] - t[j]) / den; b = (t[-2] - t[j]) / den
        cols.append(p3(z - t[j]) - a * p3(z - t[-2]) + b * p3(z - t[-1]))
        dcols.append(3 * (p2(z - t[j]) - a * p2(z - t[-2]) + b * p2(z - t[-1])))
    return np.column_stack(cols), np.column_stack(dcols)


def impute(level, form, basis):
    d = pd.read_csv(E.BASE % level)
    cats = [c for c in d.columns if c[0] == 'c' and c[1:5].isdigit()]
    d = d[(d.consumo_total > 0) & (d.renda_total_anual > 0)].reset_index(drop=True)
    w = d.consumo_total.to_numpy(float); S = d[cats].to_numpy(float) / w[:, None]
    lw = np.log(w); ly = np.log(d.renda_total_anual.to_numpy(float))
    ln_n = np.log(d.n_pessoas.clip(lower=1).to_numpy(float)); pw = d.PESO_FINAL.to_numpy(float)
    sd = lw.std(); z = (lw - lw.mean()) / sd; zy = (ly - ly.mean()) / ly.std()
    Fm = np.c_[np.ones_like(zy), zy, zy**2, zy**3, ln_n]; sw = np.sqrt(pw)[:, None]
    v = z - (Fm @ np.linalg.lstsq(Fm * sw, z[:, None] * sw, rcond=None)[0]).ravel()
    if basis == 'cubic':
        B, dB = np.c_[z, z**2, z**3], np.c_[np.ones_like(z), 2 * z, 3 * z**2]
    else:
        knots = np.quantile(z, [0.05, 0.275, 0.5, 0.725, 0.95])
        B, dB = rcs(z, knots)
        # linear tails: the derivative is constant beyond the last knot
        zz = np.linspace(knots[-1] + 0.1, knots[-1] + 3, 5)
        assert np.allclose(np.diff(rcs(zz, knots)[1], axis=0), 0, atol=1e-8)
    Z = np.c_[np.ones_like(z), B, ln_n, v]
    dZ = np.c_[np.zeros_like(z), dB, np.zeros_like(z), np.zeros_like(z)] / sd
    H = np.zeros_like(S); nsmall = 0
    for j in range(S.shape[1]):
        b = S[:, j] > 0
        if b.sum() < 30:
            nsmall += 1; continue
        y = S[b, j] if form == 'add' else np.log(S[b, j])
        coef = np.linalg.lstsq(Z[b] * sw[b], y[:, None] * sw[b], rcond=None)[0].ravel()
        slope = dZ[b] @ coef
        H[b, j] = S[b, j] + slope if form == 'add' else S[b, j] * (1 + slope)
    H += (1 - H.sum(1))[:, None] * S
    cell = (d.UF.astype(int) * 10 + d.TIPO_SITUACAO_REG.astype(int)).to_numpy()
    return S, H, w, pw / pw.sum(), cell, nsmall


def diag_market(S, H, w, idx, rng_pl):
    s = S[idx]; h = H[idx]; ww = w[idx]; k = len(idx)
    nb = (s > 0).sum(0); act = nb > 0; nb = nb[act]; s = s[:, act]; h = h[:, act]
    M = (h * ww[:, None]).T @ s / k; M = (M + M.T) / 2
    ev, V = np.linalg.eigh(M)
    res = classify(M)
    few = nb <= 3; nf = int(few.sum()); La = len(nb)

    def drop(rm):
        kp = np.ones(La, bool); kp[rm] = False
        return classify(M[np.ix_(kp, kp)]) == 1 if kp.any() else True
    if nf:
        p_drop = drop(np.where(few)[0])
        p_rand = drop(rng_pl.choice(np.where(~few)[0], size=nf, replace=False))
        order = np.argsort(nb, kind='stable'); p_next = drop(np.array([j for j in order if not few[j]][:nf]))
    else:
        p_drop = p_rand = p_next = res == 1
    dg = np.diag(M)
    return dict(res=res, mass=(V[:, 0] ** 2)[few].sum(), share=few.mean(),
                nonpos_few=bool((few & (dg <= 0)).any()), nonpos=bool((dg <= 0).any()),
                p_drop=p_drop, p_rand=p_rand, p_next=p_next, sigma=F.margin_full(S, H, w, idx)[1])


def psi2(t, p):
    """Empirical uncentered psi_2 norm: inf{c: sum p exp(t^2/c^2) <= 2}, by bisection on log c."""
    a2 = t ** 2; lo, hi = -10.0, 10.0
    lp = np.log(p)
    for _ in range(80):
        c = np.exp((lo + hi) / 2)
        x = lp + a2 / c**2; mx = x.max(); val = mx + np.log(np.exp(x - mx).sum())
        if val <= np.log(2): hi = (lo + hi) / 2
        else: lo = (lo + hi) / 2
    return np.exp(hi)


def whitened_G(S, H, w, p):
    L = S.shape[1]
    Q = np.linalg.qr(np.c_[np.ones(L), np.eye(L)[:, :L - 1]])[0][:, 1:]
    r = w / (p @ w); x = S @ Q; g = (H - S) @ Q
    m = p @ (r[:, None] * x); xc = x - m
    Om = (xc * (p * r)[:, None]).T @ xc
    ev, V = np.linalg.eigh(Om); Wi = V @ np.diag(ev ** -0.5) @ V.T
    return np.sqrt(r)[:, None] * (g @ Wi), r


if __name__ == '__main__':
    import sys
    parts = sys.argv[1] if len(sys.argv) > 1 else 'ABCD'
    full = {3: [1, 1.5, 2, 3, 5, 8], 4: [1, 2, 3, 5, 8], 5: [1, 2, 3, 5], 6: [1, 2, 3]}
    if 'A' in parts or 'C' in parts or 'D' in parts:
        for lv in [3, 4, 5, 6]:
            S, H, w, p, cell, cats = F.load_all(lv); L = S.shape[1]
            if 'D' in parts:
                nb = (S > 0).sum(0)
                say(f'(D) level {lv} L={L}: categories with fewer than 30 national buyers {(nb < 30).sum()}')
            if 'A' in parts and lv != 5:
                kmax = int(max(full[lv]) * L); sizes = pd.Series(cell).value_counts()
                elig = sizes[sizes >= 3 * kmax].index
                out = np.array([population_detail(S[cell == c], H[cell == c], w[cell == c], p[cell == c]) for c in elig], float)
                say(f'(A) level {lv} L={L}: {len(elig)} eligible cells; all goods bought in {int(out[:, 0].sum())}; '
                    f'all-goods certificate passes in {int((out[:, 1] == 1).sum())}; active-goods certificate passes in '
                    f'{int((out[:, 2] == 1).sum())} (indeterminate {int((out[:, 2] == 0).sum())})')
            if 'C' in parts:
                G, r = whitened_G(S, H, w, p)
                rng = np.random.default_rng(20261215)
                U = np.r_[np.eye(G.shape[1]), rng.standard_normal((200, G.shape[1]))]
                U /= np.linalg.norm(U, axis=1, keepdims=True)
                vals = []
                for u in U:
                    t = G @ u; sdv = np.sqrt(p @ t**2); vals.append((psi2(t, p), psi2(t, p) / sdv))
                vals = np.array(vals)
                say(f'(C) level {lv}: psi2 of v\'G max {vals[:, 0].max():.2f}, median {np.median(vals[:, 0]):.2f}; '
                    f'ratio psi2/sd max {vals[:, 1].max():.1f}, median {np.median(vals[:, 1]):.1f} (Gaussian 1.63); '
                    f'relative income r: max {r.max():.1f}, 99.9 pct {np.quantile(r, 0.999):.1f}')
            del S, H
    if 'B' in parts:
        specs = [('base', 'add', 'cubic'), ('add_rcs', 'add', 'rcs'), ('mult', 'mult', 'cubic'), ('mult_rcs', 'mult', 'rcs')]
        for lv, ratios in [(3, [3]), (4, [3, 8]), (6, [3])]:
            imps = {}
            for name, form, basis in specs:
                S, H, w, p, cell, ns = impute(lv, form, basis); L = S.shape[1]
                buy = S > 0; el = H[buy] / S[buy]
                q = np.quantile(el, [0.01, 0.5, 0.99])
                say(f'(B) level {lv} {name}: negative marginal shares among buyers {((H < 0) & buy).sum() / buy.sum():.3f}; '
                    f'elasticity 1/50/99 pct {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}, min {el.min():.1f}')
                imps[name] = H
            for c in ratios:
                rng = np.random.default_rng(20261216 + 10 * lv + c)
                idxs = list(draws(p, cell, L, full[lv], c, 300, rng))
                for name in imps:
                    rng_pl = np.random.default_rng(777)
                    r = pd.DataFrame([diag_market(S, imps[name], w, idx, rng_pl) for idx in idxs])
                    f = r[r.res != 1]
                    say(f'(B) level {lv} k/L={c} {name}: pass {(r.res == 1).mean():.3f} (indeterminate {int((r.res == 0).sum())}); '
                        f'margin q90 {np.quantile(r.sigma, 0.9):.3f}, max {r.sigma.max():.3f}; failing {len(f)}: '
                        f'nonpositive diagonal {f.nonpos.mean():.2f} (on <=3-buyer good {f.nonpos_few.mean():.2f}); '
                        f'eigvec mass on <=3-buyer goods {f.mass.mean():.2f} vs share {f.share.mean():.2f}; '
                        f'drop <=3-buyer goods {r.p_drop.mean():.3f}, placebo random {r.p_rand.mean():.3f}, next-rarest {r.p_next.mean():.3f}')
            del imps
    open('e15_log.txt' if parts == 'ABCD' else f'e15_log_{parts}.txt', 'w').write('\n'.join(log) + '\n')
