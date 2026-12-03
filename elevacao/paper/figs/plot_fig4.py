"""(2026-12-02) Figure 4 (revision 3): local markets (fixed set of UF x urban/rural cells per level, each market
at most a third of its cell, without replacement), control-function Engel imputations, full-space measures.
Left: share of markets that pass the certificate (solid: additive share model, e9 baseline; dashed: multiplicative
model, e16 'mult'). Right: 90th percentile of the full-space CES substitution margin sigma*.
Data: ../../dirL/emp/e9_results.csv, ../../dirL/emp/e16_results.csv"""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C = {11: '#257de0', 59: '#f47230', 88: '#00b894', 132: '#f2a600'}
MK = {11: 'o', 59: 's', 88: '^', 132: 'D'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'lines.linewidth': 1.5, 'lines.markersize': 4.5, 'legend.frameon': False,
                     'pdf.fonttype': 42})
d = pd.concat([pd.read_csv('../../dirL/emp/e9_results.csv'), pd.read_csv('../../dirL/emp/e16_results.csv')])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
ticks = [1, 1.5, 2, 3, 5, 8]
for L in [11, 59, 88, 132]:
    s = d[(d.L == L) & (d.tag == 'baseline')]
    ax[0].plot(s.kL, s.P, marker=MK[L], color=C[L], label=rf'$L={L}$')
    ax[1].plot(s.kL, s.sig_q90, marker=MK[L], color=C[L], label=rf'$L={L}$')
    n = d[(d.L == L) & (d.tag == 'mult')]
    ax[0].plot(n.kL, n.P, marker=MK[L], color=C[L], ls='--', mfc='white')
    ax[1].plot(n.kL, n.sig_q90, marker=MK[L], color=C[L], ls='--', mfc='white')
ax[0].plot([], [], color='#444444', ls='-', label='additive Engel')
ax[0].plot([], [], color='#444444', ls='--', label='multiplicative Engel')
for a in ax:
    a.set_xscale('log'); a.set_xticks(ticks); a.set_xticklabels([f'{t:g}' for t in ticks]); a.minorticks_off()
    a.set_xlabel(r'households per category, $k/L$')
ax[0].set_ylabel('share of markets certified'); ax[0].set_ylim(-0.03, 1.03); h, l = ax[0].get_legend_handles_labels()
ax[1].set_ylabel(r'$\sigma^*$, 90th percentile'); ax[1].set_ylim(bottom=0)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.legend(h, l, loc='lower center', ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, 0.0)); fig.savefig('fig4_pof.pdf'); plt.close(fig)
print('ok')
