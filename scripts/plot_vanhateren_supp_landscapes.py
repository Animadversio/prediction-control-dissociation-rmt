"""Appendix landscapes: leading DE versus natural-image MC over the full grid.

One figure per metric family (error, R^2, slope), rows = DE / MC mean, columns =
generalization / accentuation, plus an error figure with lambda on the y axis.
Path styling matches main Fig. 3 (plot_vanhateren_final_composite.py).
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/accentuationpredrmt-matplotlib')
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, FuncNorm
from matplotlib.lines import Line2D

BLUE='#15579b'; ORANGE='#bb4a0a'; GREEN='#238b45'
DATA=(Path(os.environ.get('STORE_DIR','.'))/'Projects/AccentuationPredRMT'/
      'vanhateren_landscape_v1_20260918')
R2_FLOOR=1e5   # R^2 is shown down to -1e5 (colorbar extends below)
SLOPE_DEC=3    # slope colour range 10^-3 .. 10^3, centred on 1


def load(path):
    with np.load(path) as z: return {k:z[k] for k in z.files}


def r2_norm():
    """0..1 linear on the upper half, -1..-1e5 logarithmic on the lower half."""
    L=np.log10(1+R2_FLOOR)
    def fwd(v):
        v=np.asarray(v,float)
        neg=np.log10(1+np.clip(-v,0,R2_FLOOR))/L
        return np.where(v>=0,.5+.5*np.minimum(v,1),.5-.5*neg)
    def inv(t):
        t=np.asarray(t,float)
        return np.where(t>=.5,2*t-1,1-10**((.5-t)*2*L))
    return FuncNorm((fwd,inv),vmin=-R2_FLOOR,vmax=1)


def slope_norm():
    def fwd(v): return np.log10(np.clip(np.asarray(v,float),1e-300,None))
    def inv(t): return 10**np.asarray(t,float)
    return FuncNorm((fwd,inv),vmin=10**-SLOPE_DEC,vmax=10**SLOPE_DEC)


SPECS={
    'error':dict(names=[('E_gen',r'Prediction error $E_{gen}/S$'),('E_acc',r'Control error $E_{acc}/S$')],
                 norm=lambda:LogNorm(1e-7,10),cmap='viridis',cb=r'$E/S$'),
    'r2':dict(names=[('R2_gen',r'Prediction $R^2_{gen}$'),('R2_acc',r'Control $R^2_{acc}$')],
              norm=r2_norm,cmap='RdYlBu',cb=r'$R^2$'),
    'slope':dict(names=[('slope_gen',r'Prediction slope$_{gen}$'),('slope_acc',r'Control slope$_{acc}$')],
                 norm=slope_norm,cmap='PuOr',cb='slope'),
}


def style():
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
                         'mathtext.fontset':'dejavusans','font.size':7,'axes.labelsize':7.2,
                         'axes.titlesize':7.6,'xtick.labelsize':6.2,'ytick.labelsize':6.2,
                         'legend.fontsize':6.4})


def render(out,c,de,mc,paths,family,yaxis):
    spec=SPECS[family]; ratio=c['ratio'][1:]
    y=c['kappa'] if yaxis=='kappa' else c['lam']
    X,Y=np.meshgrid(ratio,y); norm=spec['norm']()
    fig,axes=plt.subplots(2,2,figsize=(4.6,3.35),sharex=True,sharey=True,layout='constrained')
    for r,(rowname,src,suf) in enumerate([('DE',de,''),('Natural-image MC (mean of 100)',mc,'_mean')]):
        for col,(key,title) in enumerate(spec['names']):
            ax=axes[r,col]; Z=src[key+suf][1:].T
            if family=='r2': Z=np.maximum(Z,-R2_FLOOR)
            surf=ax.pcolormesh(X,Y,Z,shading='auto',norm=norm,cmap=spec['cmap'],rasterized=True)
            if family=='r2':
                ax.contour(X,Y,src[key+suf][1:].T,levels=[0],colors='black',linewidths=.9)
            if family=='slope':
                ax.contour(X,Y,src[key+suf][1:].T,levels=[1],colors='0.25',linewidths=.6,linestyles='-.')
            ax.plot(ratio,paths[yaxis]['gen'][1:],color='white',lw=2.4,zorder=5)
            ax.plot(ratio,paths[yaxis]['gen'][1:],color=BLUE,lw=1.2,zorder=6)
            ax.plot(ratio,paths[yaxis]['acc'][1:],color='white',lw=2.4,ls='--',zorder=5)
            ax.plot(ratio,paths[yaxis]['acc'][1:],color=ORANGE,lw=1.2,ls='--',zorder=6)
            ax.plot(ratio,paths[yaxis]['cv'][1:],color=GREEN,lw=1.1,ls=':',zorder=7)
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(y[0],y[-1])
            ax.set_xticks([1e-8,1e-6,1e-4,1e-2,1e0])
            ax.set_title(f'{rowname}: {title}' if r==0 else f'MC: {title}',fontsize=7.4)
            if col==0:
                ax.set_ylabel(r'Effective regularization $\kappa$' if yaxis=='kappa' else r'Ridge penalty $\lambda$')
            if r==1: ax.set_xlabel(r'Noise ratio $\sigma^2/S$')
            ax.text(-.02,1.03,'ABCD'[2*r+col],transform=ax.transAxes,fontsize=9.5,fontweight='bold',ha='right',va='bottom')
    cb=fig.colorbar(surf,ax=axes,extend='both' if family!='r2' else 'min',shrink=.85,fraction=.04,pad=.015)
    cb.ax.set_title(spec['cb'],fontsize=7,pad=4); cb.ax.tick_params(labelsize=6)
    if family=='r2':
        cb.set_ticks([1,.5,0,-10,-1e2,-1e3,-1e4,-1e5])
        cb.set_ticklabels(['1','0.5','0','$-10$','$-10^2$','$-10^3$','$-10^4$','$-10^5$'])
    if family=='slope':
        cb.set_ticks([10.**k for k in range(-SLOPE_DEC,SLOPE_DEC+1)])
        cb.set_ticklabels([f'$10^{{{k}}}$' if k else '1' for k in range(-SLOPE_DEC,SLOPE_DEC+1)])
    sym=r'\kappa' if yaxis=='kappa' else r'\lambda'
    handles=[Line2D([],[],color=BLUE,lw=1.4,label=rf'prediction optimum ${sym}^\star_{{gen}}$ (DE)'),
             Line2D([],[],color=ORANGE,lw=1.4,ls='--',label=rf'control optimum ${sym}^\star_{{acc}}$ (DE)'),
             Line2D([],[],color=GREEN,lw=1.3,ls=':',label='median empirical LOOCV')]
    if family=='r2': handles.append(Line2D([],[],color='black',lw=.9,label=r'$R^2=0$'))
    if family=='slope': handles.append(Line2D([],[],color='0.25',lw=.6,ls='-.',label='slope $=1$'))
    fig.legend(handles=handles,loc='outside upper center',ncol=len(handles),frameon=False,
               fontsize=5.6,handlelength=2.0,columnspacing=0.8)
    stem=f'supp_landscape_{family}_{yaxis}'
    for ext in ['pdf','png']: fig.savefig(out/f'{stem}.{ext}',dpi=220)
    plt.close(fig); print('saved',out/stem)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'figures/vanhateren_landscape/supp')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); style()
    c=load(a.data/'coordinates.npz'); de=load(a.data/'theory.npz'); mc=load(a.data/'mc_summary.npz')
    idx=load(a.data/'selected_indices.npz')
    ig=idx['gen_DE'].astype(int); ia=idx['acc_leading'].astype(int); icv=idx['sklearn_equivalent_cv'].astype(int)
    paths={ax:dict(gen=c[ax][ig],acc=c[ax][ia],cv=np.median(c[ax][icv],axis=0)) for ax in ['kappa','lam']}
    for fam in ['error','r2','slope']: render(a.out,c,de,mc,paths,fam,'kappa')
    render(a.out,c,de,mc,paths,'error','lam')


if __name__=='__main__': main()
