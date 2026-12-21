"""Publication candidates for the Van Hateren top-500 null rotation.

The numerical simulation is not rerun.  The existing plot-ready summary is
augmented once with the feature-map fragility factor

    T_F(kappa) = Tr[G (Sigma_F + kappa I)^-2 Sigma_F],

then cached as a compact CSV.  Two visual iterations are exported: v1 uses
absolute geometry values; v2 compares fold changes from the top-PC endpoint
and is also written as the adopted ``top500_prediction_null_final`` figure.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/accentuationpredrmt-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/accentuationpredrmt-xdg-cache')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from scripts.figure_export import configure_editable_pdf_fonts, save_png_pdf
from scripts.validate_vanhateren_disk_teacher import SPECTRUM_PATH
from scripts.validate_vanhateren_top_pc_tail_rotations import (
    SUMMARY_PATH,
    build_top_pc_tail_family,
    read_rows,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / 'figures' / 'null_rotations' / 'export' / 'top500_final')
DEFAULT_PLOT_DATA = (
    REPO_ROOT / 'tables' / 'vanhateren_top500_final_plot_data.csv')

BLUE = '#15579b'
ORANGE = '#bb4a0a'
GREEN = '#238b45'
GRAY = '#343434'
DEFAULT_SEED = 20260901 + 500


def write_rows(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o644)


def read_plot_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline='') as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def build_plot_rows() -> list[dict[str, float]]:
    source = [row for row in read_rows(SUMMARY_PATH)
              if int(float(row['p'])) == 500]
    fractions = np.asarray(sorted({
        float(row['tail_fraction']) for row in source}), dtype=float)
    with np.load(SPECTRUM_PATH) as spectrum:
        eigenvalues = np.asarray(spectrum['eigenvalues'], dtype=float)
        beta = np.asarray(spectrum['beta_proj'], dtype=float)
    family = build_top_pc_tail_family(
        eigenvalues, beta, 500, fractions, 0.60, DEFAULT_SEED)
    g_matrices = np.asarray(family['g_matrices'], dtype=float)
    feature_eigenvalues = np.asarray(
        family['feature_eigenvalues'], dtype=float)
    trace_g = np.asarray(family['trace_g'], dtype=float)
    fraction_to_index = {
        float(value): index for index, value in enumerate(fractions)}

    rows: list[dict[str, float]] = []
    for source_row in source:
        fraction = float(source_row['tail_fraction'])
        index = fraction_to_index[fraction]
        kappa = float(source_row['de_kappa'])
        ridge_weight = feature_eigenvalues / (
            feature_eigenvalues + kappa) ** 2
        t_f = float(np.diag(g_matrices[index]) @ ridge_weight)
        t_f_0 = float(np.diag(g_matrices[0]) @ ridge_weight)
        rows.append({
            'tail_fraction': fraction,
            'noise_signal_ratio': float(source_row['noise_signal_ratio']),
            'de_kappa': kappa,
            'trace_g': float(trace_g[index]),
            'trace_g_fold': float(trace_g[index] / trace_g[0]),
            't_f': t_f,
            't_f_fold': t_f / t_f_0,
            'de_gen_error_normalized': float(
                source_row['de_gen_error_normalized']),
            'de_acc_error_normalized': float(
                source_row['de_acc_error_normalized']),
            'de_r2_gen': float(source_row['de_r2_gen']),
            'de_r2_acc': float(source_row['de_r2_acc']),
            'mc_gen_error_normalized_mean': float(
                source_row['mc_gen_error_normalized_mean']),
            'mc_acc_error_normalized_mean': float(
                source_row['mc_acc_error_normalized_mean']),
            'mc_r2_gen_mean': float(source_row['mc_r2_gen_mean']),
            'mc_r2_acc_median': float(source_row['mc_r2_acc_median']),
        })
    return rows


def selected(rows: list[dict[str, float]], ratio: float):
    return sorted(
        [row for row in rows
         if np.isclose(row['noise_signal_ratio'], ratio)],
        key=lambda row: row['tail_fraction'])


def values(rows: list[dict[str, float]], key: str) -> np.ndarray:
    return np.asarray([row[key] for row in rows], dtype=float)


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.14, 1.07, label, transform=ax.transAxes, fontsize=10.5,
        fontweight='bold', va='bottom')


def tail_formatter(value, _position):
    if np.isclose(value, 0.0):
        return '0'
    exponent = int(np.round(np.log10(value)))
    return rf'$10^{{{exponent}}}$'


def style_tail_axis(ax) -> None:
    ax.set_xscale('symlog', linthresh=1e-6, linscale=0.55)
    ax.set_xlim(-2e-7, 1.12)
    ax.xaxis.set_major_locator(FixedLocator([0, 1e-6, 1e-4, 1e-2, 1]))
    ax.xaxis.set_major_formatter(FuncFormatter(tail_formatter))
    ax.grid(alpha=0.17, which='both')
    ax.spines[['top', 'right']].set_alpha(0.35)
    ax.set_xlabel(r'Tail loading $t=\sin^2\theta$')


def plot_geometry(
        ax, rows, ratios, green_colors, fold: bool,
        refined: bool = False) -> None:
    base = selected(rows, ratios[0])
    x = values(base, 'tail_fraction')
    trace_key = 'trace_g_fold' if fold else 'trace_g'
    tf_key = 't_f_fold' if fold else 't_f'
    ax.plot(
        x, values(base, trace_key), color=GRAY, lw=2.1,
        label=r'$\operatorname{Tr}(FF^\top)$')
    for ratio, color in zip(ratios, green_colors):
        current = selected(rows, ratio)
        ax.plot(
            x, values(current, tf_key), color=color, lw=1.45,
            label=rf'$T_F$, $\sigma^2/S={ratio:g}$')
    ax.set_yscale('log')
    if fold:
        ax.set_ylabel(
            'Relative geometry (fold change)' if refined
            else 'Fold change from top-PC endpoint')
        ax.set_title('Gradient geometry' if refined
                     else 'Gradient geometry inflation')
    else:
        ax.set_ylabel('Geometry factor')
        ax.set_title('Pixel-gradient geometry')
    ax.legend(
        fontsize=5.8, frameon=False, loc='upper left', ncol=1,
        handlelength=2.3, labelspacing=0.32)
    style_tail_axis(ax)


def plot_metric(
        ax, rows, ratios, gen_colors, acc_colors, metric: str,
        refined: bool = False) -> None:
    if metric == 'error':
        de_gen = 'de_gen_error_normalized'
        de_acc = 'de_acc_error_normalized'
        mc_gen = 'mc_gen_error_normalized_mean'
        mc_acc = 'mc_acc_error_normalized_mean'
        ax.set_yscale('log')
        ax.set_ylabel(r'Normalized error $E/S$')
        ax.set_title(
            r'Normalized error $E/S$' if refined
            else 'Error: prediction protected, control fails')
    else:
        de_gen = 'de_r2_gen'
        de_acc = 'de_r2_acc'
        mc_gen = 'mc_r2_gen_mean'
        mc_acc = 'mc_r2_acc_median'
        ax.set_yscale('symlog', linthresh=1.0)
        ax.set_ylim(-2e10, 1.08)
        ax.axhline(0.0, color='0.55', lw=0.65)
        ax.axhline(1.0, color='0.65', lw=0.65, ls=':')
        ax.set_ylabel(r'$R^2$')
        ax.set_title(
            r'Coefficient of determination $R^2$' if refined
            else r'$R^2$: prediction protected, control collapses')

    for index, (ratio, gen_color, acc_color) in enumerate(
            zip(ratios, gen_colors, acc_colors)):
        current = selected(rows, ratio)
        x = values(current, 'tail_fraction')
        alpha = 0.72 + 0.08 * index
        ax.plot(
            x, values(current, de_gen), color=gen_color, lw=1.45,
            alpha=alpha)
        ax.plot(
            x, values(current, de_acc), color=acc_color, lw=1.55,
            ls='--', alpha=alpha)
        marker_indices = np.arange(0, len(x), 8)
        ax.plot(
            x[marker_indices], values(current, mc_gen)[marker_indices],
            'o', color=gen_color, mfc='white', mec=gen_color, mew=0.65,
            ms=2.8, lw=0, alpha=0.95)
        ax.plot(
            x[marker_indices], values(current, mc_acc)[marker_indices],
            'D', color=acc_color, mfc='white', mec=acc_color, mew=0.65,
            ms=2.55, lw=0, alpha=0.95)
    style_tail_axis(ax)


def global_legend(fig, ratios, gen_colors, acc_colors) -> None:
    mc_handle = (
        Line2D([], [], color=BLUE, marker='o', mfc='white', lw=0, ms=3.2),
        Line2D([], [], color=ORANGE, marker='D', mfc='white', lw=0, ms=3.0),
    )
    semantic_handles = [
        Line2D([], [], color=BLUE, lw=1.8, label='generalization'),
        Line2D([], [], color=ORANGE, lw=1.8, ls='--',
               label='accentuation'),
        mc_handle,
    ]
    noise_handles = [
        (Line2D([], [], color=gcolor, lw=2),
         Line2D([], [], color=acolor, lw=2, ls='--'))
        for gcolor, acolor in zip(gen_colors, acc_colors)
    ]
    labels = ['generalization', 'accentuation', 'finite-$n$ MC']
    labels += [rf'$\sigma^2/S={ratio:g}$' for ratio in ratios]
    fig.legend(
        semantic_handles + noise_handles, labels, loc='upper center',
        bbox_to_anchor=(0.5, 0.925), ncol=7, frameon=False,
        fontsize=6.1, columnspacing=1.15, handlelength=2.25,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})


def render(
        rows, output_path: Path, *, fold_geometry: bool,
        refined: bool = False) -> None:
    ratios = sorted({row['noise_signal_ratio'] for row in rows})
    gen_colors = plt.cm.Blues(np.linspace(0.48, 0.90, len(ratios)))
    acc_colors = plt.cm.Oranges(np.linspace(0.48, 0.90, len(ratios)))
    green_colors = plt.cm.Greens(np.linspace(0.48, 0.90, len(ratios)))

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'mathtext.fontset': 'dejavusans',
        'font.size': 7.0,
        'axes.labelsize': 7.3,
        'axes.titlesize': 8.0,
        'xtick.labelsize': 6.4,
        'ytick.labelsize': 6.4,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.72))
    plot_geometry(
        axes[0], rows, ratios, green_colors, fold=fold_geometry,
        refined=refined)
    plot_metric(
        axes[1], rows, ratios, gen_colors, acc_colors, metric='error',
        refined=refined)
    plot_metric(
        axes[2], rows, ratios, gen_colors, acc_colors, metric='r2',
        refined=refined)
    for ax, label in zip(axes, 'ABC'):
        panel_label(ax, label)
    global_legend(fig, ratios, gen_colors, acc_colors)
    fig.suptitle(
        ('Prediction-null rotations preserve generalization while control collapses'
         if refined else
         'Prediction-null feature rotations preserve prediction but destabilize control'),
        fontsize=10.0, y=0.995)
    fig.text(
        0.5, 0.014,
        'curves: deterministic equivalent; open markers: finite-$n$ Monte Carlo '
        r'(means; median for $R^2_{acc}$)',
        ha='center', va='bottom', fontsize=5.9, color='0.30')
    fig.subplots_adjust(
        left=0.075, right=0.988, bottom=0.21, top=0.785, wspace=0.34)
    save_png_pdf(fig, output_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--plot-data', type=Path, default=DEFAULT_PLOT_DATA)
    parser.add_argument(
        '--variant', choices=('v1', 'v2', 'v3', 'all'), default='all')
    parser.add_argument('--rebuild-data', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_editable_pdf_fonts()
    if args.rebuild_data or not args.plot_data.exists():
        rows = build_plot_rows()
        write_rows(args.plot_data, rows)
    else:
        rows = read_plot_rows(args.plot_data)

    if args.variant in ('v1', 'all'):
        render(
            rows,
            args.output_dir / 'archive' / 'v1_absolute_geometry' /
            'top500_prediction_null_final_v1.png',
            fold_geometry=False)
    if args.variant in ('v2', 'all'):
        archive_path = (
            args.output_dir / 'archive' / 'v2_fold_geometry' /
            'top500_prediction_null_final_v2.png')
        render(rows, archive_path, fold_geometry=True)
    if args.variant in ('v3', 'all'):
        archive_path = (
            args.output_dir / 'archive' / 'v3_refined' /
            'top500_prediction_null_final_v3.png')
        render(rows, archive_path, fold_geometry=True, refined=True)
        render(
            rows, args.output_dir / 'top500_prediction_null_final.png',
            fold_geometry=True, refined=True)


if __name__ == '__main__':
    main()
