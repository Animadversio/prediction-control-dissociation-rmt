"""Candidate paper composites assembled from the cached 2D landscape."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/accentuationpredrmt-matplotlib')
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import SymmetricalLogLocator
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

BLUE='#15579b'; LIGHTBLUE='#489fce'; ORANGE='#bb4a0a'; LIGHTORANGE='#ee6633'
GREEN='#238b45'

# Publication exports are rendered at their intended ICLR full-text width,
# rather than as oversized figures that rely on LaTeX down-scaling.
STYLE={}


def set_style(figexport=False,font_scale=1.0):
    global STYLE
    if figexport:
        STYLE=dict(figexport=True,base=6.5,axis=7.1,tick=6.1,panel_title=7.7,
                   colorbar_title=6.8,colorbar_tick=5.8,panel_label=10.0,
                   legend=5.9,legend_title=6.0,figure_title=10.0,
                   global_legend=6.5,danger_legend=5.7)
    else:
        STYLE=dict(figexport=False,base=10,axis=10,tick=10,panel_title=11,
                   colorbar_title=8,colorbar_tick=7,panel_label=16,
                   legend=5.8,legend_title=6.1,figure_title=17,
                   global_legend=9,danger_legend=7)
    STYLE['scale']=font_scale
    for key in ['base','axis','tick','panel_title','colorbar_title','colorbar_tick',
                'panel_label','legend','legend_title','figure_title','global_legend',
                'danger_legend']:
        STYLE[key]*=font_scale
    plt.rcParams.update({
        'font.size':STYLE['base'],'axes.labelsize':STYLE['axis'],
        'xtick.labelsize':STYLE['tick'],'ytick.labelsize':STYLE['tick'],
        'legend.fontsize':STYLE['legend'],'axes.titlesize':STYLE['panel_title'],
    })


def load(path):
    with np.load(path) as z: return {k:z[k] for k in z.files}


def panel_label(ax,label):
    ax.text(-.11,1.06,label,transform=ax.transAxes,fontsize=STYLE['panel_label'],fontweight='bold',va='bottom')


def choose_noise(c,targets=(1e-3,1e-2,1e-1,1.)):
    return np.array([np.argmin(abs(np.log(c['ratio'][1:]/t)))+1 for t in targets])


def style_colorbar(cb,label,metric,side_label=False):
    cb_label=r'$R^2_{acc}$' if STYLE['figexport'] and metric=='r2' else label
    if side_label:
        cb.set_label(cb_label,fontsize=STYLE['colorbar_title'],rotation=270,labelpad=8)
    else:
        cb.ax.set_title(cb_label,fontsize=STYLE['colorbar_title'],pad=4)
    if metric=='r2':
        cb.set_ticks([-10,-8,-6,-4,-2,0,1])
        cb.set_ticklabels(['-10','-8','-6','-4','-2','0','1'])
    cb.ax.tick_params(labelsize=STYLE['colorbar_tick'])


def heatmap(ax,c,values,metric,title,paths,show_ylabel=True,path_halo=True,
            prediction_halo=False,cv_halo=False,r2_danger_cmap=False,
            add_colorbar=True):
    ratio=c['ratio'][1:]; kappa=c['kappa']; keep=kappa<=10
    X,Y=np.meshgrid(ratio,kappa[keep]); Z=values[1:,keep].T
    if metric in ('error','acc_error'):
        vmin=1e-5
        surface=ax.pcolormesh(X,Y,Z,shading='auto',norm=LogNorm(vmin,2),cmap='viridis',rasterized=True)
        label=r'$E_{acc}/S$' if metric=='acc_error' else r'$E_{gen}/S$'
    else:
        clipped=np.clip(Z,-10,1)
        if r2_danger_cmap:
            # Center the diverging map on the scientifically meaningful
            # R^2=0 boundary: red is dangerous, green is protected.
            norm=TwoSlopeNorm(vmin=-10,vcenter=0,vmax=1)
            cmap='RdYlGn'
        else:
            norm=Normalize(-10,1)
            cmap='RdYlBu'
        surface=ax.pcolormesh(X,Y,clipped,shading='auto',norm=norm,cmap=cmap,rasterized=True)
        # The zero contour is the interpretable danger boundary: below it the
        # accentuation response is worse than the constant-mean baseline.
        ax.contour(X,Y,Z,levels=[0],colors='black',linewidths=1.15)
        ax.legend(
            handles=[Line2D([],[],color='black',lw=1.15,
                            label=r'$R^2_{acc}=0$ boundary' if STYLE['figexport'] else r'$R^2_{acc}=0$ danger boundary')],
            loc='lower left',fontsize=STYLE['danger_legend'],framealpha=.88,
        )
        label=r'$R^2_{acc}$ (clipped below $-10$)'
    # The comparison layouts use white halos for visibility.  The cleaner
    # three-landscape candidate deliberately tests the paths without them.
    if path_halo:
        ax.plot(ratio,paths['kgen'][1:],color='white',lw=3.2,zorder=5)
    elif prediction_halo:
        ax.plot(ratio,paths['kgen'][1:],color='white',lw=2.8,zorder=5)
    ax.plot(ratio,paths['kgen'][1:],color=BLUE,lw=1.65,zorder=6)
    if path_halo:
        ax.plot(ratio,paths['kacc'][1:],color='white',lw=3.2,ls='--',zorder=5)
    ax.plot(ratio,paths['kacc'][1:],color=ORANGE,lw=1.7,ls='--',zorder=6)
    if cv_halo:
        ax.plot(ratio,paths['kcv'][1:],color='white',lw=2.8,ls='-',zorder=4)
    ax.plot(ratio,paths['kcv'][1:],color=GREEN,lw=1.3,ls=':',zorder=5)
    for target in [1e-3,1e-2,1e-1,1]:
        ax.axvline(target,color='white' if target==1 else 'gray',lw=1.2 if target==1 else .55,ls=':' if target!=1 else '-.',alpha=.8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(kappa[0],10)
    ax.set_xlabel(r'Noise ratio $\sigma^2/S$' if STYLE['figexport'] else r'Noise / signal variance $\sigma^2/S$')
    if show_ylabel:
        ax.set_ylabel(r'Regularization $\kappa$' if STYLE['figexport'] else r'Effective regularization $\kappa$')
    else:
        ax.tick_params(axis='y',left=False,labelleft=False)
    ax.tick_params(labelsize=STYLE['tick'])
    ax.set_title(title,fontsize=STYLE['panel_title'])
    if add_colorbar:
        cb=ax.figure.colorbar(surface,ax=ax,
                              pad=.012 if STYLE['figexport'] else .022,
                              fraction=.035 if STYLE['figexport'] else .044)
        # A horizontal title above the colorbar avoids collisions with the next
        # panel's vertical y-axis label.
        style_colorbar(cb,label,metric)
    return surface,label


def slice_panel(ax,c,de,mc,metric,paths,label,figexport=False,simple_title=False,
                legend_outside=False,symlog_minor=False):
    ii=choose_noise(c)
    gen_colors=plt.cm.Blues(np.linspace(.45,.92,len(ii)))
    acc_colors=plt.cm.Oranges(np.linspace(.45,.92,len(ii)))
    k=c['kappa']; keep=k<=3
    gen='E_gen' if metric=='error' else 'R2_gen'; acc='E_acc' if metric=='error' else 'R2_acc'
    for rank,(i,gcolor,acolor) in enumerate(zip(ii,gen_colors,acc_colors)):
        lw=2.6 if rank==len(ii)-1 else 1.25; alpha=1 if rank==len(ii)-1 else .67
        ax.plot(k[keep],de[gen][i,keep],color=gcolor,lw=lw,alpha=alpha)
        ax.plot(k[keep],de[acc][i,keep],color=acolor,lw=lw,ls='--',alpha=alpha)
        if rank==len(ii)-1:
            for name,marker,color in [(gen,'o',gcolor),(acc,'D',acolor)]:
                ax.fill_between(k[keep],mc[name+'_q10'][i,keep],mc[name+'_q90'][i,keep],color=color,alpha=.10)
                ax.plot(k[keep],mc[name+'_mean'][i,keep],color=color,marker=marker,markevery=28,ms=3,mfc='white',lw=.7)
            ax.axvline(paths['kgen'][i],color='white',lw=3.5,zorder=2)
            ax.axvline(paths['kgen'][i],color=BLUE,lw=1.5,zorder=3)
            ax.axvline(paths['kacc'][i],color='white',lw=3.5,ls='--',zorder=2)
            ax.axvline(paths['kacc'][i],color=ORANGE,lw=1.5,ls='--',zorder=3)
    ax.set_xscale('log'); ax.set_xlim(k[0],3); ax.grid(alpha=.17)
    ax.set_xlabel(r'Effective regularization $\kappa$')
    if metric=='error':
        ax.set_yscale('log'); ax.set_ylim(1e-6,2); ax.set_ylabel(r'Normalized error $E/S$')
    else:
        ax.set_yscale('symlog',linthresh=1); ax.set_ylim(-1e3,1.08)
        if symlog_minor:
            ax.yaxis.set_minor_locator(SymmetricalLogLocator(
                base=10,linthresh=1,subs=np.arange(2,10)))
            ax.tick_params(axis='y',which='minor',length=3,width=.7)
        if figexport:
            ax.set_ylabel('')
            ax.text(.018,.5,r'$R^2$',transform=ax.transAxes,rotation=90,
                    ha='left',va='center',fontsize=STYLE['axis'])
        else:
            ax.set_ylabel(r'$R^2$')
        ax.axhline(0,color='gray',lw=.7); ax.axhline(1,color='gray',lw=.7,ls=':')
    highlighted_ratio=c['ratio'][ii[-1]]
    if figexport:
        short_title='Error vs regularization' if metric=='error' else r'$R^2$ vs regularization'
        ax.set_title(short_title,fontsize=STYLE['panel_title'])
    else:
        if simple_title:
            ax.set_title('Error vs regularization' if metric=='error' else r'$R^2$ vs regularization',
                         fontsize=STYLE['panel_title'])
        else:
            ax.set_title(
                'Fixed-noise slices through the landscape\n'
                + rf'DE: curves; MC: open markers + 10–90% band at $\sigma^2/S={highlighted_ratio:g}$',
                fontsize=10.5*STYLE['scale'],
            )
    # Pair the blue and orange swatches so every noise level visibly shows the
    # matched shades used for prediction and control curves.
    noise_handles=[
        (Line2D([],[],color=gcolor,lw=2),Line2D([],[],color=acolor,lw=2))
        for gcolor,acolor in zip(gen_colors,acc_colors)
    ]
    noise_labels=([rf'{c["ratio"][i]:g}' for i in ii] if figexport else
                  [rf'$\sigma^2/S={c["ratio"][i]:g}$' for i in ii])
    style_handles=[
        Line2D([],[],color=BLUE,lw=2,label='prediction / generalization (DE)'),
        Line2D([],[],color=ORANGE,lw=2,ls='--',label='control / accentuation (DE)'),
        Line2D([],[],color='0.35',marker='o',mfc='white',lw=.8,ms=4,
               label='MC mean (highlighted noise)'),
        Patch(facecolor='0.5',alpha=.16,edgecolor='none',
              label='MC 10–90% trials (highlighted noise)'),
        Line2D([],[],color=BLUE,lw=1.5,label=r'$\kappa^*_{gen}$'),
        Line2D([],[],color=ORANGE,lw=1.5,ls='--',label=r'$\kappa^*_{acc}$'),
    ]
    if figexport:
        # The subtitle carries estimator/objective semantics; keeping only the
        # paired noise swatches makes the smallest paper text substantially larger.
        ax.legend(handles=noise_handles,labels=noise_labels,ncol=2,
                  fontsize=STYLE['legend'],loc='best',framealpha=.92,
                  title=r'Noise $\sigma^2/S$ (pred. | control)',
                  title_fontsize=STYLE['legend_title'],
                  handler_map={tuple: HandlerTuple(ndivide=None,pad=.15)})
    else:
        handles=style_handles+noise_handles
        labels=[h.get_label() for h in style_handles]+noise_labels
        legend_kwargs=dict(handles=handles,labels=labels,ncol=2,
                           fontsize=5.8*STYLE['scale']*(1.15 if legend_outside else 1),
                           framealpha=.92,
                           title='Blue | orange = prediction | control; paired shades = noise',
                           title_fontsize=6.1*STYLE['scale']*(1.15 if legend_outside else 1),
                           handler_map={tuple: HandlerTuple(ndivide=None,pad=.15)})
        if legend_outside:
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),borderaxespad=0,**legend_kwargs)
        else:
            ax.legend(loc='best',**legend_kwargs)
    ax.tick_params(labelsize=STYLE['tick'])
    panel_label(ax,label)


def selected_path_panel(spec,c,de,mc,idx,cv_eval,paths,label,figexport=False,
                        show_reg_panel=True,legend_outside=False,symlog_minor=False):
    if show_reg_panel:
        sub=GridSpecFromSubplotSpec(2,1,subplot_spec=spec,height_ratios=[2.3,1],hspace=.08)
        ax=plt.gcf().add_subplot(sub[0]); reg=plt.gcf().add_subplot(sub[1],sharex=ax)
    else:
        ax=plt.gcf().add_subplot(spec); reg=None
    ratio=c['ratio'][1:]; i=np.arange(1,len(c['ratio'])); j=idx['gen_DE'][1:].astype(int)
    for name,color,marker in [('R2_gen',BLUE,'o'),('R2_acc',ORANGE,'D')]:
        short='Gen' if name=='R2_gen' else 'Acc'
        de_label=f'{short}: DE path' if figexport else f'{name}: DE-opt path'
        mc_label=f'{short}: MC@DE' if figexport else f'{name}: MC at DE path'
        cv_label=f'{short}: empirical CV' if figexport else f'{name}: empirical CV'
        ax.plot(ratio,de[name][i,j],color=color,lw=2,label=de_label)
        ax.fill_between(ratio,mc[name+'_q10'][i,j],mc[name+'_q90'][i,j],color=color,alpha=.11)
        ax.plot(ratio,mc[name+'_mean'][i,j],color=color,marker=marker,markevery=8,ms=3,mfc='white',lw=.7,label=mc_label)
        values=cv_eval[name][:,1:]
        ax.plot(ratio,values.mean(0),color=color,ls=':',lw=1.5,label=cv_label)
    ax.set_xscale('log'); ax.set_yscale('symlog',linthresh=1); ax.set_ylim(-1e2,1.08)
    if symlog_minor:
        ax.yaxis.set_minor_locator(SymmetricalLogLocator(
            base=10,linthresh=1,subs=np.arange(2,10)))
        ax.tick_params(axis='y',which='minor',length=3,width=.7)
    ax.axhline(0,color='gray',lw=.7); ax.axhline(1,color='gray',lw=.7,ls=':'); ax.grid(alpha=.17)
    if figexport:
        ax.set_ylabel('')
        ax.text(.018,.5,r'$R^2$',transform=ax.transAxes,rotation=90,
                ha='left',va='center',fontsize=STYLE['axis'])
    else:
        ax.set_ylabel(r'$R^2$')
    ax.set_title('Prediction-selected path',fontsize=STYLE['panel_title'])
    if figexport:
        ax.text(.03,.06,'Blue/orange: gen./acc.\nsolid/open/dotted: DE/MC/CV',
                transform=ax.transAxes,ha='left',va='bottom',fontsize=STYLE['legend'],
                bbox=dict(facecolor='white',edgecolor='0.8',alpha=.88,pad=1.5))
    if not figexport:
        if legend_outside:
            ax.legend(fontsize=STYLE['legend']*1.15,ncol=2,loc='upper center',
                      bbox_to_anchor=(.5,-.20),borderaxespad=0)
        else:
            ax.legend(fontsize=STYLE['legend'],ncol=2,loc='lower left')
    if show_reg_panel:
        plt.setp(ax.get_xticklabels(),visible=False)
    else:
        ax.set_xlabel(r'Noise / signal variance $\sigma^2/S$')
        ax.tick_params(labelsize=STYLE['tick'])
        panel_label(ax,label)
        return
    reg.plot(ratio,paths['kgen'][1:],color=BLUE,lw=1.8,label=r'$\kappa^*_{gen}$' if figexport else r'$\kappa^*_{gen,DE}$')
    reg.plot(ratio,paths['kacc'][1:],color=ORANGE,lw=1.5,ls='--',label=r'$\kappa^*_{acc}$' if figexport else r'$\kappa^*_{acc,DE}$')
    cv_k=c['kappa'][idx['sklearn_equivalent_cv'][:,1:].astype(int)]
    reg.fill_between(ratio,np.quantile(cv_k,.1,axis=0),np.quantile(cv_k,.9,axis=0),color=GREEN,alpha=.14)
    reg.plot(ratio,np.median(cv_k,axis=0),color=GREEN,lw=1.5,ls=':',label='CV median' if figexport else 'empirical CV median')
    reg.set_xscale('log'); reg.set_yscale('log'); reg.grid(alpha=.17)
    if figexport:
        reg.set_ylabel('')
        reg.text(.018,.5,r'$\kappa$',transform=reg.transAxes,rotation=90,
                 ha='left',va='center',fontsize=STYLE['axis'])
    else:
        reg.set_ylabel(r'$\kappa$')
    reg.set_xlabel(r'Noise ratio $\sigma^2/S$' if figexport else r'Noise / signal variance $\sigma^2/S$')
    if not figexport:
        reg.legend(fontsize=STYLE['legend'],ncol=1,loc='upper left')
    ax.tick_params(labelsize=STYLE['tick']); reg.tick_params(labelsize=STYLE['tick'])
    panel_label(ax,label)


def build(data,out,compare):
    set_style(False)
    c=load(data/'coordinates.npz'); de=load(data/'theory.npz'); mc=load(data/'mc_summary.npz')
    idx=load(data/'selected_indices.npz'); cv_eval=load(data/'cv_selected_evaluations.npz')
    cv_k=c['kappa'][idx['sklearn_equivalent_cv'].astype(int)]
    paths=dict(kgen=c['kappa'][idx['gen_DE'].astype(int)],kacc=c['kappa'][idx['acc_leading'].astype(int)],kcv=np.median(cv_k,axis=0))
    if compare:
        fig=plt.figure(figsize=(20,10.5)); gs=GridSpec(2,12,figure=fig,height_ratios=[1,1.08],hspace=.30,wspace=1.12)
        top=[(gs[0,0:3],de['E_gen'],'error','DE: prediction error'),(gs[0,3:6],mc['E_gen_mean'],'error','Natural-image MC: prediction error'),(gs[0,6:9],de['R2_acc'],'r2','DE: control $R^2$'),(gs[0,9:12],mc['R2_acc_mean'],'r2','Natural-image MC: control $R^2$')]
        for n,(spec,z,metric,title) in enumerate(top):
            ax=fig.add_subplot(spec); heatmap(ax,c,z,metric,title,paths,show_ylabel=n==0); panel_label(ax,chr(65+n))
        bottom_labels=['E','F','G']; stem='paper_composite_de_mc'
    else:
        fig=plt.figure(figsize=(17,10.5)); gs=GridSpec(2,6,figure=fig,height_ratios=[1,1.05],hspace=.30,wspace=.98)
        for n,(spec,z,metric,title) in enumerate([(gs[0,0:3],de['E_gen'],'error','DE prediction-error landscape'),(gs[0,3:6],de['R2_acc'],'r2','DE control-danger landscape')]):
            ax=fig.add_subplot(spec); heatmap(ax,c,z,metric,title,paths,show_ylabel=True); panel_label(ax,chr(65+n))
        bottom_labels=['C','D','E']; stem='paper_composite_clean_de'
    slice_panel(fig.add_subplot(gs[1,0:2] if not compare else gs[1,0:4]),c,de,mc,'error',paths,bottom_labels[0])
    slice_panel(fig.add_subplot(gs[1,2:4] if not compare else gs[1,4:8]),c,de,mc,'r2',paths,bottom_labels[1])
    selected_path_panel(gs[1,4:6] if not compare else gs[1,8:12],c,de,mc,idx,cv_eval,paths,bottom_labels[2])
    handles=[Line2D([],[],color=BLUE,lw=2,label=r'prediction optimum $\kappa^*_{gen}$'),Line2D([],[],color=ORANGE,lw=1.8,ls='--',label=r'control optimum $\kappa^*_{acc}$'),Line2D([],[],color=GREEN,lw=1.6,ls=':',label='empirical CV median')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.982),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('Prediction and control select different paths through the noise–regularization landscape',fontsize=17,y=.999)
    fig.subplots_adjust(top=.92,bottom=.07,left=.055,right=.98)
    for ext in ['png','pdf']: fig.savefig(out/f'{stem}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def build_three_landscapes(data,out,figexport=False,font_scale=1.0,
                           simple_titles=False,stem_override=None,
                           legend_outside=False,show_reg_panel=True,
                           symlog_minor=False):
    """DE-only candidate that makes both risk valleys explicit in the top row."""
    set_style(figexport,font_scale)
    c=load(data/'coordinates.npz'); de=load(data/'theory.npz'); mc=load(data/'mc_summary.npz')
    idx=load(data/'selected_indices.npz'); cv_eval=load(data/'cv_selected_evaluations.npz')
    cv_k=c['kappa'][idx['sklearn_equivalent_cv'].astype(int)]
    paths=dict(kgen=c['kappa'][idx['gen_DE'].astype(int)],
               kacc=c['kappa'][idx['acc_leading'].astype(int)],
               kcv=np.median(cv_k,axis=0))
    fig=plt.figure(figsize=(5.08,4.5) if figexport else (19,10.5))
    gs=GridSpec(2,12,figure=fig,height_ratios=[1,1.08],
                hspace=.68 if figexport else .31,
                wspace=1.55 if figexport else 1.08)
    if figexport or simple_titles:
        top=[
            (gs[0,0:4],de['E_gen'],'error','Prediction error (DE)'),
            (gs[0,4:8],de['E_acc'],'acc_error','Control error (DE)'),
            (gs[0,8:12],de['R2_acc'],'r2',r'Control $R^2$ (DE)'),
        ]
    else:
        top=[
            (gs[0,0:4],de['E_gen'],'error',r'DE: prediction error $E_{gen}/S$'),
            (gs[0,4:8],de['E_acc'],'acc_error',r'DE: control error $E_{acc}/S$'),
            (gs[0,8:12],de['R2_acc'],'r2',r'DE: control $R^2_{acc}$'),
        ]
    top_axes=[]; top_surfaces=[]
    for n,(spec,z,metric,title) in enumerate(top):
        ax=fig.add_subplot(spec)
        surface,_=heatmap(ax,c,z,metric,title,paths,show_ylabel=n==0,path_halo=False,
                          prediction_halo=metric=='r2',cv_halo=True,
                          r2_danger_cmap=metric=='r2',add_colorbar=not figexport)
        top_axes.append(ax); top_surfaces.append(surface)
        panel_label(ax,chr(65+n))
    if figexport:
        cb=fig.colorbar(top_surfaces[1],ax=top_axes[1],pad=.018,fraction=.035)
        style_colorbar(cb,r'$E/S$','error')
        cb=fig.colorbar(top_surfaces[2],ax=top_axes[2],pad=.012,fraction=.035)
        style_colorbar(cb,r'$R^2_{acc}$','r2')
    slice_panel(fig.add_subplot(gs[1,0:4]),c,de,mc,'error',paths,'D',figexport,
                simple_titles,legend_outside,False)
    slice_panel(fig.add_subplot(gs[1,4:8]),c,de,mc,'r2',paths,'E',figexport,
                simple_titles,legend_outside,symlog_minor)
    selected_path_panel(gs[1,8:12],c,de,mc,idx,cv_eval,paths,'F',figexport,
                        show_reg_panel,legend_outside,symlog_minor)
    handles=[
        Line2D([],[],color=BLUE,lw=2,label=r'prediction optimum $\kappa^*_{gen}$'),
        Line2D([],[],color=ORANGE,lw=1.8,ls='--',label=r'control optimum $\kappa^*_{acc}$'),
        Line2D([],[],color=GREEN,lw=1.6,ls=':',label='empirical CV median'),
    ]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.976 if figexport else .982),ncol=3,
               frameon=False,fontsize=STYLE['global_legend'])
    fig.suptitle('Prediction and control select different regularization paths' if figexport or simple_titles else
                 'Prediction and control valleys occupy different paths through the same landscape',
                 fontsize=STYLE['figure_title'],y=.999)
    if figexport:
        fig.text(.36,.475,
                 r'D–E: DE lines; MC open markers + 10–90% band at $\sigma^2/S=1$',
                 ha='center',va='center',fontsize=STYLE['legend_title'])
        fig.subplots_adjust(top=.875,bottom=.075,left=.075,right=.992)
        stem='paper_composite_default_best_figexport'
    else:
        fig.subplots_adjust(top=.92,bottom=.07,left=.055,right=.98)
        stem=stem_override or 'paper_composite_three_landscapes_de'
    for ext in ['png','pdf']:
        fig.savefig(out/f'{stem}.{ext}',dpi=400 if figexport else 180,
                    bbox_inches='tight')
    plt.close(fig)


def build_three_landscapes_de_mc_rows(data,out,figexport=False):
    """Three matched DE/MC landscape columns with the 1D diagnostics below."""
    set_style(figexport)
    c=load(data/'coordinates.npz'); de=load(data/'theory.npz'); mc=load(data/'mc_summary.npz')
    idx=load(data/'selected_indices.npz'); cv_eval=load(data/'cv_selected_evaluations.npz')
    cv_k=c['kappa'][idx['sklearn_equivalent_cv'].astype(int)]
    paths=dict(kgen=c['kappa'][idx['gen_DE'].astype(int)],
               kacc=c['kappa'][idx['acc_leading'].astype(int)],
               kcv=np.median(cv_k,axis=0))
    fig=plt.figure(figsize=(5.08,6.25) if figexport else (19,15.2))
    gs=GridSpec(3,12,figure=fig,height_ratios=[1,1,1.08],
                hspace=.62 if figexport else .34,
                wspace=1.55 if figexport else 1.08)
    if figexport:
        rows=[
            [(de['E_gen'],'error','Prediction error (DE)'),
             (de['E_acc'],'acc_error','Control error (DE)'),
             (de['R2_acc'],'r2',r'Control $R^2$ (DE)')],
            [(mc['E_gen_mean'],'error','Prediction error (MC mean)'),
             (mc['E_acc_mean'],'acc_error','Control error (MC mean)'),
             (mc['R2_acc_mean'],'r2',r'Control $R^2$ (MC mean)')],
        ]
    else:
        rows=[
            [(de['E_gen'],'error',r'DE: prediction error $E_{gen}/S$'),
             (de['E_acc'],'acc_error',r'DE: control error $E_{acc}/S$'),
             (de['R2_acc'],'r2',r'DE: control $R^2_{acc}$')],
            [(mc['E_gen_mean'],'error',r'Natural-image MC mean: prediction error $E_{gen}/S$'),
             (mc['E_acc_mean'],'acc_error',r'Natural-image MC mean: control error $E_{acc}/S$'),
             (mc['R2_acc_mean'],'r2',r'Natural-image MC mean: control $R^2_{acc}$')],
        ]
    label_ord=0
    for row_i,row in enumerate(rows):
        row_axes=[]; row_surfaces=[]
        for col_i,(z,metric,title) in enumerate(row):
            ax=fig.add_subplot(gs[row_i,4*col_i:4*(col_i+1)])
            surface,_=heatmap(ax,c,z,metric,title,paths,show_ylabel=col_i==0,path_halo=False,
                              prediction_halo=metric=='r2',cv_halo=True,
                              r2_danger_cmap=metric=='r2',add_colorbar=not figexport)
            row_axes.append(ax); row_surfaces.append(surface)
            if row_i==0:
                ax.set_xlabel('')
                ax.tick_params(axis='x',labelbottom=False)
            panel_label(ax,chr(65+label_ord))
            label_ord+=1
        if figexport:
            cb=fig.colorbar(row_surfaces[1],ax=row_axes[1],pad=.018,fraction=.035)
            style_colorbar(cb,r'$E/S$','error')
            cb=fig.colorbar(row_surfaces[2],ax=row_axes[2],pad=.012,fraction=.035)
            style_colorbar(cb,r'$R^2_{acc}$','r2')
    slice_panel(fig.add_subplot(gs[2,0:4]),c,de,mc,'error',paths,'G',figexport)
    slice_panel(fig.add_subplot(gs[2,4:8]),c,de,mc,'r2',paths,'H',figexport)
    selected_path_panel(gs[2,8:12],c,de,mc,idx,cv_eval,paths,'I',figexport)
    handles=[
        Line2D([],[],color=BLUE,lw=2,label=r'prediction optimum $\kappa^*_{gen}$'),
        Line2D([],[],color=ORANGE,lw=1.8,ls='--',label=r'control optimum $\kappa^*_{acc}$'),
        Line2D([],[],color=GREEN,lw=1.6,ls=':',label='empirical CV median'),
    ]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.984 if figexport else .988),ncol=3,
               frameon=False,fontsize=STYLE['global_legend'])
    fig.suptitle('Prediction and control landscapes: DE versus natural-image Monte Carlo' if figexport else
                 'Prediction and control landscapes: deterministic equivalent versus natural-image Monte Carlo',
                 fontsize=STYLE['figure_title'],y=.999)
    if figexport:
        fig.text(.36,.315,
                 r'G–H: DE lines; MC open markers + 10–90% band at $\sigma^2/S=1$',
                 ha='center',va='center',fontsize=STYLE['legend_title'])
        fig.subplots_adjust(top=.91,bottom=.045,left=.075,right=.992)
        stem='paper_composite_three_landscapes_de_mc_rows_figexport'
    else:
        fig.subplots_adjust(top=.945,bottom=.05,left=.055,right=.98)
        stem='paper_composite_three_landscapes_de_mc_rows'
    for ext in ['png','pdf']:
        fig.savefig(out/f'{stem}.{ext}',dpi=400 if figexport else 180,
                    bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--figexport-only',action='store_true',help='render only the ICLR-width final exports')
    p.add_argument('--font-variants-only',action='store_true',help='render large-canvas font-scale variants only')
    p.add_argument('--refined25-only',action='store_true',
                   help='render the adopted +25%% large-canvas version with external legends and no F subpanel')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans'})
    if args.font_variants_only:
        for scale,tag in [(1.15,'fontplus15'),(1.25,'fontplus25'),(1.35,'fontplus35')]:
            build_three_landscapes(
                args.data,args.out,font_scale=scale,simple_titles=True,
                stem_override=f'paper_composite_three_landscapes_de_{tag}',
            )
        print(f'Saved large-canvas font variants to {args.out}',flush=True)
        return
    if args.refined25_only:
        build_three_landscapes(
            args.data,args.out,font_scale=1.25,simple_titles=True,
            stem_override='paper_composite_three_landscapes_de_fontplus25_refined',
            legend_outside=True,show_reg_panel=False,symlog_minor=True,
        )
        print(f'Saved refined +25% large-canvas version to {args.out}',flush=True)
        return
    if not args.figexport_only:
        build(args.data,args.out,False)
        build(args.data,args.out,True)
        build_three_landscapes(args.data,args.out)
        build_three_landscapes_de_mc_rows(args.data,args.out)
    build_three_landscapes(args.data,args.out,figexport=True)
    build_three_landscapes_de_mc_rows(args.data,args.out,figexport=True)
    what='ICLR-width *_figexport files' if args.figexport_only else 'screen candidates and ICLR-width *_figexport files'
    print(f'Saved {what} to {args.out}',flush=True)


if __name__=='__main__': main()
