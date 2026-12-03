"""(2026-12-02) Paper figures 1-4 from CSV data (make_data.py, make_data_pof.py) and closed forms."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C=['#257de0','#f47230','#00b894','#f2a600']; MK=['o','s','^','D']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666',
    'axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666','axes.grid':True,'grid.color':'#e6e6e6',
    'grid.linewidth':0.6,'lines.linewidth':1.5,'lines.markersize':4.5,'legend.frameon':False,'pdf.fonttype':42})
cstar=lambda r: 1/(1-np.sqrt(1-r*r))
# Fig 1
d=pd.read_csv('fig1_threshold.csv'); fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for i,r in enumerate([0.95,0.8,0.6]):
    s=d[(d.panel=='A')&(d.rho==r)]; ax[0].plot(s.kL,s.P,marker=MK[i],color=C[i],label=rf'$\rho={r}$')
    ax[0].axvline(cstar(r),color=C[i],ls='--',lw=0.9)
ax[0].set_xlabel(r'households per good, $k/L$'); ax[0].set_ylabel(r'probability of certification'); ax[0].legend(loc='lower right')
for i,L in enumerate([25,100,400]):
    s=d[(d.panel=='B')&(d.L==L)]; ax[1].plot(s.f,s.P,marker=MK[i],color=C[i],label=rf'$L={L}$')
ax[1].axvline(1,color='#666666',ls='--',lw=0.9); ax[1].set_xlabel(r'$(k/L)/c^*(\rho)$, $\rho=0.8$'); ax[1].legend(loc='lower right')
fig.tight_layout(); fig.savefig('fig1_threshold.pdf'); plt.close(fig)
# Fig 2 phase diagram (closed form)
fig,ax=plt.subplots(figsize=(4.4,3.0))
for i,r in enumerate([0.95,0.8,0.6]):
    a,b=(1+r)/2,(1-r)/2; v=np.linspace(1e-4,6,4000); u=a*v/(a*v+b*(1+v)); g=u*u+v*v; x=a*(1-u)*(1-g/u)-b*(1+v)
    ok=(-x>=0)&(-x<=0.6); ax.plot(-x[ok],1/g[ok],color=C[i],label=rf'$\rho={r}$')
ax.axhline(1,color='#666666',ls=':',lw=0.9); ax.set_xlabel(r'substitution shift $\tau$'); ax.set_ylabel(r'households per good, $k/L$')
ax.set_ylim(0,6); ax.legend(loc='upper right'); ax.text(0.17,3.7,'Law of Demand holds',color='#666666'); ax.text(0.02,0.35,'fails',color='#666666')
fig.tight_layout(); fig.savefig('fig3_phase.pdf'); plt.close(fig)
# Fig 3
a3=pd.read_csv('fig3a_rich.csv'); fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for i,c in enumerate([3.5,5.0,8.0]):
    s=a3[a3.kL==c]; ax[0].plot(s.f,s.P,marker=MK[i],color=C[i],label=rf'$k/L={c:g}$ ($W_{{crit}}={s.Wcrit.iloc[0]:.0f}$)')
ax[0].axvline(1,color='#666666',ls='--',lw=0.9); ax[0].set_xlabel(r'$W/W_{crit}$'); ax[0].set_ylabel(r'probability of certification'); ax[0].legend(loc='lower left')
try:
    b3=pd.read_csv('fig_wealth_growth.csv')
    for i,dn in enumerate(b3.dist.unique()):
        s=b3[b3.dist==dn]; ax[1].plot(s.L,s.k50L,marker=MK[i],color=C[i],label=dn.replace('sigma',r'$\sigma$').replace('alpha',r'$\alpha$'))
    ax[1].set_xscale('log'); ax[1].set_xticks([25,50,100,200,400]); ax[1].set_xticklabels(['25','50','100','200','400']); ax[1].minorticks_off(); ax[1].axhline(2.5,color='#666666',ls=':',lw=0.9)
    ax[1].set_xlabel(r'number of goods $L$'); ax[1].set_ylabel(r'$k/L$ at probability 1/2'); ax[1].legend(loc='upper left')
except FileNotFoundError: pass
fig.tight_layout(); fig.savefig('fig2_wealth.pdf'); plt.close(fig)
# Fig 4
a4=pd.read_csv('fig4a_pof.csv'); fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for i,L in enumerate(sorted(a4.L.unique())):
    s=a4[a4.L==L]; ax[0].plot(s.kL,s.P,marker=MK[i],color=C[i],label=rf'$L={L}$')
ax[0].set_xscale('log'); ax[0].set_xticks([0.5,1,2,5,10,20,30]); ax[0].set_xticklabels(['0.5','1','2','5','10','20','30']); ax[0].minorticks_off(); ax[0].set_xlabel(r'households per good, $k/L$'); ax[0].set_ylabel(r'probability of certification'); ax[0].legend(loc='lower right')
b4=pd.read_csv('fig4b_buyers.csv'); bins=[(1,1,'1'),(2,2,'2'),(3,4,'3-4'),(5,9,'5-9'),(10,10**9,'10+')]
xs=[];ps=[];es=[]
for lo,hi,lab in bins:
    s=b4[(b4.minbuyers>=lo)&(b4.minbuyers<=hi)].PD; p=s.mean(); n=len(s); xs.append(lab); ps.append(p); es.append(1.96*np.sqrt(max(p*(1-p),1e-9)/n))
ax[1].errorbar(range(len(xs)),ps,yerr=es,fmt='o',color=C[0],capsize=3); ax[1].set_xticks(range(len(xs))); ax[1].set_xticklabels(xs)
ax[1].set_xlabel(r'buyers of the rarest good ($L=59$)'); ax[1].set_ylabel(r'probability of certification'); ax[1].set_ylim(0,1.05)
fig.tight_layout(); fig.savefig('fig4_pof_old_resampling.pdf'); plt.close(fig)
print('ok')
