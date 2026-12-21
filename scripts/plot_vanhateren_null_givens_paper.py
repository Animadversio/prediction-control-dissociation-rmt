"""Paper-size export of the p=16 Givens null rotation (appendix figure).

Same data and panels as ``analyze_vanhateren_null_rotation_gap.plot_overview``
(tables/vanhateren_null_rotation_gap_summary.csv), rendered at print width
without the suptitle/footer, whose content moves to the LaTeX caption.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/accentuationpredrmt-matplotlib')
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / 'tables' / 'vanhateren_null_rotation_gap_summary.csv'
OUT = REPO / 'figures' / 'null_rotations' / 'vanhateren_null_givens_full_metrics_paper'


def rows_for(rows, ratio):
    return sorted([r for r in rows if abs(float(r['noise_signal_ratio']) - ratio) < 1e-12],
                  key=lambda r: float(r['low_fraction']))


def arr(rows, key):
    return np.asarray([float(r[key]) for r in rows])


def main():
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans',
                         'mathtext.fontset': 'dejavusans', 'font.size': 7, 'axes.labelsize': 7.2,
                         'axes.titlesize': 7.6, 'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2,
                         'legend.fontsize': 5.9})
    with open(SUMMARY) as f:
        rows = list(csv.DictReader(f))
    ratios = sorted({float(r['noise_signal_ratio']) for r in rows})
    colors = plt.get_cmap('viridis')(np.linspace(0.08, 0.90, len(ratios)))
    base = rows_for(rows, ratios[0]); x = arr(base, 'low_fraction')
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True, layout='constrained')

    geo = axes[0, 0]
    geo.plot(x, arr(base, 'trace_g'), color='0.15', lw=1.5)
    geo.set_yscale('log'); geo.set_ylabel(r'$\operatorname{Tr}(FF^\top)$')
    twin = geo.twinx()
    twin.plot(x, arr(base, 'effective_rank_g'), color='0.55', lw=1.1, ls='--')
    twin.set_ylabel(r'effective rank of $FF^\top$', color='0.42')
    twin.tick_params(axis='y', colors='0.42', labelsize=6.2)
    geo.set_title('Gradient geometry changes')

    pred = ((axes[0, 1], 'gen_error_normalized', r'$E_{gen}/S$', 'log', 'Prediction error: invariant'),
            (axes[0, 2], 'r2_gen', r'$R^2_{gen}$', 'linear', r'Prediction $R^2$: invariant'))
    acc = ((axes[1, 0], 'acc_error_normalized', r'$E_{acc}/S$', 'log', 'Control error'),
           (axes[1, 1], 'r2_acc', r'$R^2_{acc}$', 'symlog', r'Control $R^2$'),
           (axes[1, 2], 'slope_acc', r'slope$_{acc}$', 'log', 'Control slope'))
    marks = np.arange(0, len(x), 5)
    for color, ratio in zip(colors, ratios):
        sel = rows_for(rows, ratio)
        for ax, m, yl, sc, _ in pred:
            ax.plot(x, arr(sel, f'de_{m}'), color=color, lw=1.3)
            ax.plot(x[marks], arr(sel, f'mc_{m}')[marks], 'o', color=color, ms=2.6,
                    mec='white', mew=0.35, label=rf'$\sigma^2/S={ratio:g}$')
            ax.set_ylabel(yl); ax.set_yscale(sc)
        for ax, m, yl, sc, _ in acc:
            g = 'gaussian_r2_acc_median' if m == 'r2_acc' else f'gaussian_{m}'
            mc = 'mc_r2_acc_median' if m == 'r2_acc' else f'mc_{m}'
            ax.plot(x, arr(sel, f'de_{m}'), color=color, lw=1.0, ls=':')
            ax.plot(x, arr(sel, g), color=color, lw=1.4)
            ax.plot(x[marks], arr(sel, mc)[marks], 'o', color=color, ms=2.6, mec='black', mew=0.3)
            ax.set_ylabel(yl)
            if sc == 'symlog':
                ax.set_yscale('symlog', linthresh=1.0); ax.axhline(0, color='0.55', lw=0.6, ls='--')
            else:
                ax.set_yscale(sc)
            if m == 'slope_acc':
                ax.axhline(1.0, color='0.55', lw=0.6, ls='--')
    for ax, *_, t in pred + acc:
        ax.set_title(t)
    axes[1, 1].set_yticks([1, 0, -1e1, -1e3, -1e5, -1e7])
    axes[0, 1].legend(ncol=2, loc='center right', handletextpad=0.2, columnspacing=0.6,
                      borderpad=0.3, framealpha=0.9)
    axes[1, 0].legend(handles=[
        plt.Line2D([], [], color='0.2', lw=1.0, ls=':', label='leading DE'),
        plt.Line2D([], [], color='0.2', lw=1.4, label='Gaussian distributional DE'),
        plt.Line2D([], [], marker='o', color='0.2', lw=0, ms=3, label='Monte Carlo')],
        loc='lower right', framealpha=0.9, borderpad=0.3)
    for ax in axes.ravel():
        ax.grid(alpha=0.18, which='both'); ax.spines[['top', 'right']].set_alpha(0.35)
    for ax in axes[1]:
        ax.set_xlabel(r'low-variance fraction $\sin^2\theta$')
    for ax, lab in zip(axes.ravel(), 'ABCDEF'):
        ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontsize=9.5, fontweight='bold',
                ha='right', va='bottom')
    for ext in ('pdf', 'png'):
        fig.savefig(OUT.with_suffix('.' + ext), dpi=220)
    print('saved', OUT)


if __name__ == '__main__':
    main()
