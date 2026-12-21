"""Held-out CV for each finite-sample top-500 prediction-null rotation.

Unlike the main top-PC rotation experiment, this backup experiment does not
reuse a DE-selected penalty.  Every trial shares the same latent Gaussian
inputs, teacher responses, response noise, and train/validation split across
rotations, but constructs a distinct finite-sample feature matrix for every
rotation and independently selects ridge alpha by held-out prediction MSE.

Population second moments are identical across rotations; their realized
training Gram matrices and validation predictions are not forced to match.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/accentuationpredrmt-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/accentuationpredrmt-xdg-cache')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from threadpoolctl import threadpool_limits

from rmt_core import SpectrumKappa
from scripts.figure_export import configure_editable_pdf_fonts, save_png_pdf
from scripts.storage_paths import configured_bulk_path, require_bulk_path
from scripts.validate_ffhq_disk_teacher import configure_logger
from scripts.validate_vanhateren_disk_teacher import SPECTRUM_PATH
from scripts.validate_vanhateren_top_pc_tail_rotations import (
    SUMMARY_PATH as ORACLE_SUMMARY_PATH,
    build_top_pc_tail_family,
    read_rows,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = configured_bulk_path(
    'tables/vanhateren_top500_empirical_cv_cases.npz')
SUMMARY_PATH = (
    REPO_ROOT / 'tables' / 'vanhateren_top500_empirical_cv_summary.csv')
TF_SUMMARY_PATH = (
    REPO_ROOT / 'tables' / 'vanhateren_top500_empirical_cv_tf_summary.csv')
OUTPUT_DIR = (
    REPO_ROOT / 'figures' / 'null_rotations' / 'export' / 'top500_final' /
    'empirical_cv_backup')
FIGURE_PATH = OUTPUT_DIR / 'top500_empirical_cv_backup.png'
COMPARISON_FIGURE_PATH = OUTPUT_DIR / 'top500_empirical_cv_vs_de_mc.png'
TF_COMPARISON_FIGURE_PATH = (
    OUTPUT_DIR / 'top500_empirical_cv_tf_vs_de_mc.png')
TF_THEORY_EMPHASIS_FIGURE_PATH = (
    OUTPUT_DIR / 'top500_empirical_cv_tf_vs_de_mc_theory_emphasis.png')
TF_NATIVE_TEXT_FIGURE_PATH = (
    OUTPUT_DIR / 'top500_empirical_cv_tf_vs_de_mc_native_text.png')
CONFIG_PATH = OUTPUT_DIR / 'config.json'
LOG_PATH = REPO_ROOT / 'logs' / 'vanhateren_top500_empirical_cv.log'

BLUE = '#15579b'
ORANGE = '#bb4a0a'
GREEN = '#238b45'
DEFAULT_RATIOS = np.asarray([0.01, 0.1, 1.0, 10.0])


def shared_latent_samples(family, n_samples: int, rng):
    """Sample one underlying Gaussian input, factorized into P/R/V blocks."""
    constraints = np.asarray(family['constraint_basis'], dtype=float)
    left_factor = np.asarray(family['left_factor'], dtype=float)
    root_r = np.asarray(family['root_r'], dtype=float)
    rank = constraints.shape[1]
    latent = rng.standard_normal((n_samples, rank))
    projection = latent @ left_factor.T
    residual = rng.standard_normal((n_samples, root_r.shape[0])) @ root_r.T
    tail = rng.standard_normal((n_samples, root_r.shape[0])) @ root_r.T
    return latent, projection, residual, tail


def ridge_holdout_select(
        x_train: np.ndarray, y_train: np.ndarray,
        x_validation: np.ndarray, y_validation: np.ndarray,
        alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select one alpha per response column using held-out prediction MSE."""
    gram = x_train.T @ x_train
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    rhs = eigenvectors.T @ (x_train.T @ y_train)
    coefficients = rhs[None, :, :] / (
        eigenvalues[None, :, None] + alphas[:, None, None])
    validation_eigenbasis = x_validation @ eigenvectors
    predictions = np.einsum(
        'np,apr->nar', validation_eigenbasis, coefficients,
        optimize=True)
    mse = np.mean(
        (predictions - y_validation[:, None, :]) ** 2, axis=0)
    selected_indices = np.argmin(mse, axis=0)
    n_targets = y_train.shape[1]
    selected_eigenbasis = np.column_stack([
        coefficients[selected_indices[target], :, target]
        for target in range(n_targets)
    ])
    weights = eigenvectors @ selected_eigenbasis
    selected_mse = mse[selected_indices, np.arange(n_targets)]
    return weights, selected_indices, selected_mse


def evaluate_population(family, weights: np.ndarray, map_index: int):
    feature_eigenvalues = np.asarray(
        family['feature_eigenvalues'], dtype=float)
    teacher = np.asarray(family['feature_teacher'], dtype=float)
    teacher_overlap = np.asarray(family['teacher_overlap'], dtype=float)
    residual_signal = float(family['residual_signal'])
    signal = float(family['signal'])
    metric = np.asarray(family['g_matrices'][map_index], dtype=float)
    difference = weights - teacher[:, None]
    gen_error = residual_signal + np.sum(
        feature_eigenvalues[:, None] * difference ** 2, axis=0)
    numerator = teacher_overlap @ weights
    denominator = np.einsum(
        'pr,pq,qr->r', weights, metric, weights, optimize=True)
    slope = numerator / denominator
    return {
        'gen_error_normalized': gen_error / signal,
        'r2_gen': 1.0 - gen_error / signal,
        'acc_error_normalized': (1.0 - slope) ** 2,
        'r2_acc': 1.0 - (1.0 - denominator / numerator) ** 2,
    }


def simulate(
        family, ratios: np.ndarray, alphas: np.ndarray, n_train: int,
        n_validation: int, n_trials: int, seed: int, threads: int,
        progress: bool, logger: logging.Logger):
    fractions = np.asarray(family['tail_fraction'], dtype=float)
    signal = float(family['signal'])
    sigmas = np.sqrt(ratios * signal)
    constraints = np.asarray(family['constraint_basis'], dtype=float)
    beta = np.asarray(family['population_beta'], dtype=float)
    teacher_latent = constraints.T @ beta
    n_ratios = len(ratios)
    shape = (n_trials, len(fractions), n_ratios)
    output = {
        name: np.empty(shape, dtype=float)
        for name in (
            'alpha_cv', 'validation_mse', 'gen_error_normalized',
            'r2_gen', 'acc_error_normalized', 'r2_acc')
    }
    output['alpha_at_boundary'] = np.empty(shape, dtype=bool)
    rng = np.random.default_rng(seed)
    iterator = range(n_trials)
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator, desc='top-500 separate held-out CV',
                            unit='trial')
        except ImportError:
            pass

    with threadpool_limits(limits=threads):
        for trial in iterator:
            latent, projection, residual, tail = shared_latent_samples(
                family, n_train + n_validation, rng)
            teacher_signal = latent @ teacher_latent
            response_noise = rng.standard_normal(
                (n_train + n_validation, n_ratios))
            responses = (
                teacher_signal[:, None] + response_noise * sigmas[None, :])
            for map_index, fraction in enumerate(fractions):
                features = (
                    projection + np.sqrt(1.0 - fraction) * residual
                    + np.sqrt(fraction) * tail)
                weights, selected_indices, validation_mse = (
                    ridge_holdout_select(
                        features[:n_train], responses[:n_train],
                        features[n_train:], responses[n_train:], alphas))
                metrics = evaluate_population(family, weights, map_index)
                output['alpha_cv'][trial, map_index] = alphas[selected_indices]
                output['validation_mse'][trial, map_index] = validation_mse
                output['alpha_at_boundary'][trial, map_index] = np.isin(
                    selected_indices, [0, len(alphas) - 1])
                for name, value in metrics.items():
                    output[name][trial, map_index] = value
            logger.info(
                'trial %d/%d complete; alpha boundary fraction %.3f',
                trial + 1, n_trials,
                np.mean(output['alpha_at_boundary'][trial]))
    return output


def summary_rows(fractions, ratios, raw, oracle_rows):
    oracle_by_ratio = {
        float(ratio): sorted(
            [row for row in oracle_rows
             if int(float(row['p'])) == 500
             and np.isclose(float(row['noise_signal_ratio']), ratio)],
            key=lambda row: float(row['tail_fraction']))
        for ratio in ratios
    }
    rows = []
    for map_index, fraction in enumerate(fractions):
        for ratio_index, ratio in enumerate(ratios):
            candidates = oracle_by_ratio[float(ratio)]
            oracle = min(
                candidates,
                key=lambda row: abs(float(row['tail_fraction']) - fraction))
            if not np.isclose(
                    float(oracle['tail_fraction']), fraction,
                    rtol=1e-10, atol=1e-14):
                raise ValueError(
                    f'No oracle summary point matches tail fraction {fraction}')
            row = {
                'map_index': map_index,
                'tail_fraction': float(fraction),
                'noise_signal_ratio': float(ratio),
                'trials': raw['alpha_cv'].shape[0],
                'oracle_de_alpha_cv': float(oracle['de_alpha_cv']),
                'oracle_de_gen_error_normalized': float(
                    oracle['de_gen_error_normalized']),
                'oracle_de_acc_error_normalized': float(
                    oracle['de_acc_error_normalized']),
                'oracle_de_r2_gen': float(oracle['de_r2_gen']),
                'oracle_de_r2_acc': float(oracle['de_r2_acc']),
                'alpha_boundary_fraction': float(np.mean(
                    raw['alpha_at_boundary'][:, map_index, ratio_index])),
            }
            for metric in (
                    'alpha_cv', 'validation_mse', 'gen_error_normalized',
                    'r2_gen', 'acc_error_normalized', 'r2_acc'):
                values = raw[metric][:, map_index, ratio_index]
                row[f'{metric}_mean'] = float(np.mean(values))
                row[f'{metric}_median'] = float(np.median(values))
                row[f'{metric}_q10'] = float(np.quantile(values, 0.10))
                row[f'{metric}_q90'] = float(np.quantile(values, 0.90))
            rows.append(row)
    return rows


def write_summary(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o644)


def read_summary(path: Path):
    with path.open(newline='') as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def select_rows(rows, ratio):
    return sorted(
        [row for row in rows
         if np.isclose(row['noise_signal_ratio'], ratio)],
        key=lambda row: row['map_index'])


def array(rows, key):
    return np.asarray([row[key] for row in rows], dtype=float)


SUPERSCRIPT_TRANSLATION = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def unicode_power_of_ten(exponent: int) -> str:
    return '10' + str(int(exponent)).translate(SUPERSCRIPT_TRANSLATION)


def tail_formatter(value, _position, plain_text: bool = False):
    if np.isclose(value, 0.0):
        return '0'
    exponent = int(np.round(np.log10(value)))
    if plain_text:
        return unicode_power_of_ten(exponent)
    return rf'$10^{{{exponent}}}$'


def plain_log_formatter(value, _position):
    if np.isclose(value, 0.0):
        return '0'
    sign = '−' if value < 0 else ''
    magnitude = abs(value)
    exponent = int(np.round(np.log10(magnitude)))
    if not np.isclose(magnitude, 10.0 ** exponent, rtol=1e-8):
        return ''
    if exponent == 0:
        return sign + '1'
    return sign + unicode_power_of_ten(exponent)


def style_tail_axis(ax, plain_text: bool = False):
    ax.set_xscale('symlog', linthresh=1e-6, linscale=0.55)
    ax.set_xlim(-2e-7, 1.12)
    ax.xaxis.set_major_locator(FixedLocator([0, 1e-6, 1e-4, 1e-2, 1]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, position: tail_formatter(
            value, position, plain_text=plain_text)))
    ax.grid(alpha=0.17, which='both')
    ax.spines[['top', 'right']].set_alpha(0.35)
    ax.set_xlabel(
        'Tail loading t = sin²θ' if plain_text
        else r'Tail loading $t=\sin^2\theta$')


def panel_label(ax, label):
    ax.text(-0.14, 1.07, label, transform=ax.transAxes, fontsize=10.5,
            fontweight='bold', va='bottom')


def plot_summary(rows, path: Path) -> None:
    ratios = sorted({row['noise_signal_ratio'] for row in rows})
    gen_colors = plt.cm.Blues(np.linspace(0.48, 0.90, len(ratios)))
    acc_colors = plt.cm.Oranges(np.linspace(0.48, 0.90, len(ratios)))
    cv_colors = plt.cm.Greens(np.linspace(0.48, 0.90, len(ratios)))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'font.size': 7.0, 'axes.labelsize': 7.3, 'axes.titlesize': 8.0,
        'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.72))

    for ratio, color in zip(ratios, cv_colors):
        current = select_rows(rows, ratio)
        x = array(current, 'tail_fraction')
        axes[0].fill_between(
            x, array(current, 'alpha_cv_q10'),
            array(current, 'alpha_cv_q90'), color=color, alpha=0.13,
            linewidth=0)
        axes[0].plot(
            x, array(current, 'alpha_cv_median'), color=color, lw=1.6,
            label=rf'$\sigma^2/S={ratio:g}$')
        axes[0].axhline(
            current[0]['oracle_de_alpha_cv'], color=color, lw=0.9, ls=':')
    axes[0].set_yscale('log')
    axes[0].set_ylabel(r'Selected ridge penalty $\alpha_{CV}$')
    axes[0].set_title('Separate held-out CV selection')
    axes[0].legend(fontsize=5.8, frameon=False, loc='upper left')
    style_tail_axis(axes[0])

    metric_specs = (
        (axes[1], 'gen_error_normalized', 'acc_error_normalized',
         'Normalized error $E/S$', 'log'),
        (axes[2], 'r2_gen', 'r2_acc', r'$R^2$', 'symlog'),
    )
    for ax, gen_metric, acc_metric, title, scale in metric_specs:
        for ratio, gen_color, acc_color in zip(
                ratios, gen_colors, acc_colors):
            current = select_rows(rows, ratio)
            x = array(current, 'tail_fraction')
            for metric, color, linestyle in (
                    (gen_metric, gen_color, '-'),
                    (acc_metric, acc_color, '--')):
                ax.fill_between(
                    x, array(current, f'{metric}_q10'),
                    array(current, f'{metric}_q90'), color=color,
                    alpha=0.08, linewidth=0)
                ax.plot(
                    x, array(current, f'{metric}_median'), color=color,
                    lw=1.5, ls=linestyle)
                ax.plot(
                    x, array(current, f'oracle_de_{metric}'), color=color,
                    lw=0.85, ls=':', alpha=0.9)
        ax.set_yscale(scale, linthresh=1.0) if scale == 'symlog' else ax.set_yscale(scale)
        if scale == 'symlog':
            ax.set_ylim(-2e10, 1.08)
            ax.axhline(0, color='0.55', lw=0.65)
            ax.axhline(1, color='0.65', lw=0.65, ls=':')
        ax.set_ylabel(title)
        ax.set_title(title)
        style_tail_axis(ax)

    for ax, label in zip(axes, 'ABC'):
        panel_label(ax, label)
    semantic = [
        Line2D([], [], color=BLUE, lw=1.8, label='generalization'),
        Line2D([], [], color=ORANGE, lw=1.8, ls='--',
               label='accentuation'),
        Line2D([], [], color='0.3', lw=1.5, label='empirical CV median'),
        Line2D([], [], color='0.3', lw=0.9, ls=':',
               label='oracle DE-selected reference'),
    ]
    noise_handles = [
        (Line2D([], [], color=g, lw=2),
         Line2D([], [], color=a, lw=2, ls='--'))
        for g, a in zip(gen_colors, acc_colors)]
    labels = [handle.get_label() for handle in semantic]
    labels += [rf'$\sigma^2/S={ratio:g}$' for ratio in ratios]
    fig.legend(
        semantic + noise_handles, labels, loc='upper center',
        bbox_to_anchor=(0.5, 0.925), ncol=8, frameon=False,
        fontsize=5.8, columnspacing=0.9, handlelength=2.1,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
    fig.suptitle(
        'Prediction-null rotations with finite-sample held-out CV',
        fontsize=10.0, y=0.995)
    fig.text(
        0.5, 0.014,
        'solid/dashed: empirical-CV trial median; bands: 10–90%; '
        'dotted: oracle DE-selected reference',
        ha='center', fontsize=5.9, color='0.30')
    fig.subplots_adjust(
        left=0.075, right=0.988, bottom=0.21, top=0.785, wspace=0.34)
    save_png_pdf(fig, path, dpi=300)
    plt.close(fig)


def matched_de_mc_rows(current, oracle_rows, ratio):
    """Match fixed-DE-alpha MC summaries to the empirical-CV grid."""
    candidates = [
        row for row in oracle_rows
        if int(float(row['p'])) == 500
        and np.isclose(float(row['noise_signal_ratio']), ratio)
    ]
    matched = []
    for row in current:
        fraction = float(row['tail_fraction'])
        candidate = min(
            candidates,
            key=lambda source: abs(float(source['tail_fraction']) - fraction))
        if not np.isclose(
                float(candidate['tail_fraction']), fraction,
                rtol=1e-10, atol=1e-14):
            raise ValueError(
                f'No fixed-DE MC point matches tail fraction {fraction}')
        matched.append(candidate)
    return matched


def build_tf_summary_rows(
        family, raw, n_train: int, ratios, fractions, oracle_rows):
    """Summarize exact T_F(kappa) induced by each trial's selected alpha."""
    feature_eigenvalues = np.asarray(
        family['feature_eigenvalues'], dtype=float)
    diagonal_g = np.diagonal(
        np.asarray(family['g_matrices'], dtype=float), axis1=1, axis2=2)
    solver = SpectrumKappa(
        feature_eigenvalues, len(feature_eigenvalues) / n_train)
    unique_alphas = np.unique(raw['alpha_cv'])
    kappa_by_alpha = {
        float(alpha): float(solver(float(alpha) / n_train))
        for alpha in unique_alphas
    }
    rows = []
    for map_index, fraction in enumerate(fractions):
        for ratio_index, ratio in enumerate(ratios):
            alphas = raw['alpha_cv'][:, map_index, ratio_index]
            kappas = np.asarray([
                kappa_by_alpha[float(alpha)] for alpha in alphas])
            weights = feature_eigenvalues[None, :] / (
                feature_eigenvalues[None, :] + kappas[:, None]) ** 2
            values = weights @ diagonal_g[map_index]
            fixed = matched_de_mc_rows(
                [{'tail_fraction': float(fraction)}], oracle_rows,
                float(ratio))[0]
            de_kappa = float(fixed['de_kappa'])
            de_weights = feature_eigenvalues / (
                feature_eigenvalues + de_kappa) ** 2
            rows.append({
                'map_index': map_index,
                'tail_fraction': float(fraction),
                'noise_signal_ratio': float(ratio),
                'trials': len(values),
                'de_kappa': de_kappa,
                'de_t_f': float(diagonal_g[map_index] @ de_weights),
                'cv_t_f_mean': float(np.mean(values)),
                'cv_t_f_median': float(np.median(values)),
                'cv_t_f_q10': float(np.quantile(values, 0.10)),
                'cv_t_f_q90': float(np.quantile(values, 0.90)),
            })
    return rows


def plot_cv_vs_de_mc(
        rows, oracle_rows, path: Path, tf_rows=None,
        theory_emphasis: bool = False,
        plain_text_labels: bool = False) -> None:
    """Compare separately CV-selected MC with MC at the DE-selected penalty."""
    ratios = sorted({row['noise_signal_ratio'] for row in rows})
    gen_colors = plt.cm.Blues(np.linspace(0.48, 0.90, len(ratios)))
    acc_colors = plt.cm.Oranges(np.linspace(0.48, 0.90, len(ratios)))
    cv_colors = plt.cm.Greens(np.linspace(0.48, 0.90, len(ratios)))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'font.size': 7.0, 'axes.labelsize': 7.3, 'axes.titlesize': 8.0,
        'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.86))

    for ratio, color in zip(ratios, cv_colors):
        current = select_rows(tf_rows if tf_rows is not None else rows, ratio)
        x = array(current, 'tail_fraction')
        if tf_rows is None:
            lower = array(current, 'alpha_cv_q10')
            upper = array(current, 'alpha_cv_q90')
            median = array(current, 'alpha_cv_median')
            reference = np.full_like(
                x, current[0]['oracle_de_alpha_cv'])
        else:
            lower = array(current, 'cv_t_f_q10')
            upper = array(current, 'cv_t_f_q90')
            median = array(current, 'cv_t_f_median')
            reference = array(current, 'de_t_f')
        axes[0].fill_between(
            x, lower, upper, color=color, alpha=0.13, linewidth=0)
        axes[0].plot(
            x, median, color=color, lw=1.6,
            label=(f'σ²/S = {ratio:g}' if plain_text_labels
                   else rf'$\sigma^2/S={ratio:g}$'))
        axes[0].plot(x, reference, color=color, lw=0.9, ls=':')
    axes[0].set_yscale('log')
    if tf_rows is None:
        axes[0].set_ylabel(r'Selected ridge penalty $\alpha_{CV}$')
        axes[0].set_title('Separate held-out CV selection')
    else:
        axes[0].set_ylabel(
            'Geometry factor TF(κ)' if plain_text_labels
            else r'Geometry factor $T_F(\kappa)$')
        axes[0].set_title(
            'Control-variance geometry TF(κ)' if plain_text_labels
            else r'Control-variance geometry $T_F(\kappa)$')
    if plain_text_labels:
        axes[0].yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    axes[0].legend(fontsize=5.8, frameon=False, loc='upper left')
    style_tail_axis(axes[0], plain_text=plain_text_labels)

    metric_specs = (
        (axes[1], 'gen_error_normalized', 'acc_error_normalized',
         'mc_gen_error_normalized_mean', 'mc_acc_error_normalized_mean',
         ('Normalized error E/S' if plain_text_labels
          else 'Normalized error $E/S$'), 'log'),
        (axes[2], 'r2_gen', 'r2_acc',
         'mc_r2_gen_mean', 'mc_r2_acc_median',
         'R²' if plain_text_labels else r'$R^2$', 'symlog'),
    )
    for ax, gen_metric, acc_metric, de_mc_gen, de_mc_acc, title, scale in metric_specs:
        for ratio, gen_color, acc_color in zip(
                ratios, gen_colors, acc_colors):
            current = select_rows(rows, ratio)
            fixed = matched_de_mc_rows(current, oracle_rows, ratio)
            x = array(current, 'tail_fraction')
            marker_indices = np.unique(np.r_[np.arange(0, len(x), 2), len(x) - 1])
            for metric, color, linestyle in (
                    (gen_metric, gen_color, '-'),
                    (acc_metric, acc_color, '--')):
                ax.fill_between(
                    x, array(current, f'{metric}_q10'),
                    array(current, f'{metric}_q90'), color=color,
                    alpha=0.08, linewidth=0)
                ax.plot(
                    x, array(current, f'{metric}_median'), color=color,
                    lw=1.1 if theory_emphasis else 1.5, ls=linestyle,
                    zorder=2)
                ax.plot(
                    x, array(current, f'oracle_de_{metric}'), color=color,
                    lw=1.25 if theory_emphasis else 0.85, ls=':',
                    alpha=1.0 if theory_emphasis else 0.9,
                    zorder=4 if theory_emphasis else 3)
            ax.plot(
                x[marker_indices], array(fixed, de_mc_gen)[marker_indices],
                'o', color=gen_color, mfc='white', mec=gen_color, mew=0.7,
                ms=3.0, lw=0, zorder=5)
            ax.plot(
                x[marker_indices], array(fixed, de_mc_acc)[marker_indices],
                'D', color=acc_color, mfc='white', mec=acc_color, mew=0.7,
                ms=2.7, lw=0, zorder=5)
        ax.set_yscale(scale, linthresh=1.0) if scale == 'symlog' else ax.set_yscale(scale)
        if scale == 'symlog':
            ax.set_ylim(-2e10, 1.08)
            ax.axhline(0, color='0.55', lw=0.65)
            ax.axhline(1, color='0.65', lw=0.65, ls=':')
        ax.set_ylabel(title)
        ax.set_title(title)
        if plain_text_labels:
            ax.yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
        style_tail_axis(ax, plain_text=plain_text_labels)

    for ax, label in zip(axes, 'ABC'):
        panel_label(ax, label)
    de_mc_handle = (
        Line2D([], [], color=BLUE, marker='o', mfc='white', lw=0, ms=3.3),
        Line2D([], [], color=ORANGE, marker='D', mfc='white', lw=0, ms=3.0),
    )
    semantic = [
        Line2D([], [], color=BLUE, lw=1.8, label='generalization'),
        Line2D([], [], color=ORANGE, lw=1.8, ls='--',
               label='accentuation'),
        Line2D([], [], color='0.3', lw=1.5,
               label='empirical-CV MC median'),
        de_mc_handle,
        Line2D([], [], color='0.3', lw=0.9, ls=':',
               label='DE theory'),
    ]
    noise_handles = [
        (Line2D([], [], color=g, lw=2),
         Line2D([], [], color=a, lw=2, ls='--'))
        for g, a in zip(gen_colors, acc_colors)]
    labels = [
        'generalization', 'accentuation', 'empirical-CV MC median',
        ('MC at DE-selected α' if plain_text_labels
         else r'MC at DE-selected $\alpha$'),
        'DE theory']
    labels += [
        (f'σ²/S = {ratio:g}' if plain_text_labels
         else rf'$\sigma^2/S={ratio:g}$')
        for ratio in ratios]
    fig.legend(
        semantic + noise_handles, labels, loc='upper center',
        bbox_to_anchor=(0.5, 0.925), ncol=5, frameon=False,
        fontsize=5.8, columnspacing=0.9, handlelength=2.1,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
    fig.suptitle(
        ('Prediction-null rotations: geometry and ridge-selection checks'
         if tf_rows is not None else
         'Prediction-null rotations: empirical CV versus DE-selected ridge'),
        fontsize=10.0, y=0.995)
    fig.text(
        0.5, 0.012,
        ('curves/bands: separate empirical CV (median, 10–90%); '
         'open markers: finite-n MC at DE-selected α; dotted: DE theory'
         if plain_text_labels else
         'curves/bands: separate empirical CV (median, 10–90%); '
         r'open markers: finite-$n$ MC at DE-selected $\alpha$; dotted: DE theory'),
        ha='center', fontsize=5.8, color='0.30')
    fig.subplots_adjust(
        left=0.075, right=0.988, bottom=0.205, top=0.745, wspace=0.34)
    save_png_pdf(fig, path, dpi=300)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-train', type=int, default=1000)
    parser.add_argument('--n-validation', type=int, default=500)
    parser.add_argument('--n-trials', type=int, default=30)
    parser.add_argument('--n-log-tail', type=int, default=16)
    parser.add_argument('--min-tail', type=float, default=1e-6)
    parser.add_argument('--ratios', type=float, nargs='+',
                        default=DEFAULT_RATIOS.tolist())
    parser.add_argument('--alpha-grid-size', type=int, default=71)
    parser.add_argument('--alpha-min-exp', type=float, default=-2.0)
    parser.add_argument('--alpha-max-exp', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=20260922)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--raw-path', type=Path, default=RAW_PATH)
    parser.add_argument('--summary-path', type=Path, default=SUMMARY_PATH)
    parser.add_argument('--tf-summary-path', type=Path,
                        default=TF_SUMMARY_PATH)
    parser.add_argument('--figure-path', type=Path, default=FIGURE_PATH)
    parser.add_argument('--comparison-figure-path', type=Path,
                        default=COMPARISON_FIGURE_PATH)
    parser.add_argument('--tf-comparison-figure-path', type=Path,
                        default=TF_COMPARISON_FIGURE_PATH)
    parser.add_argument('--tf-theory-emphasis-figure-path', type=Path,
                        default=TF_THEORY_EMPHASIS_FIGURE_PATH)
    parser.add_argument('--tf-native-text-figure-path', type=Path,
                        default=TF_NATIVE_TEXT_FIGURE_PATH)
    parser.add_argument('--config-path', type=Path, default=CONFIG_PATH)
    parser.add_argument('--log-path', type=Path, default=LOG_PATH)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    configure_editable_pdf_fonts()
    if args.plot_only:
        rows = read_summary(args.summary_path)
        oracle_rows = read_rows(ORACLE_SUMMARY_PATH)
        tf_rows = read_summary(args.tf_summary_path)
        plot_summary(rows, args.figure_path)
        plot_cv_vs_de_mc(
            rows, oracle_rows, args.comparison_figure_path)
        plot_cv_vs_de_mc(
            rows, oracle_rows, args.tf_comparison_figure_path,
            tf_rows=tf_rows)
        plot_cv_vs_de_mc(
            rows, oracle_rows, args.tf_theory_emphasis_figure_path,
            tf_rows=tf_rows, theory_emphasis=True)
        plot_cv_vs_de_mc(
            rows, oracle_rows, args.tf_native_text_figure_path,
            tf_rows=tf_rows, theory_emphasis=True,
            plain_text_labels=True)
        return

    ratios = np.asarray(args.ratios, dtype=float)
    fractions = np.concatenate((
        [0.0], np.geomspace(args.min_tail, 1.0, args.n_log_tail)))
    alphas = np.logspace(
        args.alpha_min_exp, args.alpha_max_exp, args.alpha_grid_size)
    config = {
        'n_train': args.n_train, 'n_validation': args.n_validation,
        'n_trials': args.n_trials, 'tail_fraction': fractions.tolist(),
        'ratios': ratios.tolist(), 'alphas': alphas.tolist(),
        'seed': args.seed, 'p': 500,
        'selection': 'separate held-out prediction MSE per trial and rotation',
        'pairing': 'shared latent inputs, response noise, and split across rotations',
        'fit_intercept': False,
    }
    raw_path = require_bulk_path(
        args.raw_path, 'Van Hateren top-500 empirical-CV raw cache')
    logger = configure_logger(args.log_path)
    if raw_path.exists() and not args.force:
        raise FileExistsError(
            f'{raw_path} exists; use --plot-only or --force intentionally')

    with np.load(SPECTRUM_PATH) as spectrum:
        eigenvalues = np.asarray(spectrum['eigenvalues'], dtype=float)
        beta = np.asarray(spectrum['beta_proj'], dtype=float)
    family = build_top_pc_tail_family(
        eigenvalues, beta, 500, fractions, 0.60, 20260901 + 500)
    family['population_beta'] = np.sqrt(eigenvalues) * beta

    start = time.perf_counter()
    raw = simulate(
        family, ratios, alphas, args.n_train, args.n_validation,
        args.n_trials, args.seed, args.threads, not args.no_progress, logger)
    elapsed = time.perf_counter() - start
    logger.info('simulation complete in %.1fs (%.2fmin)', elapsed, elapsed / 60)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        raw_path, tail_fraction=fractions, ratios=ratios, alphas=alphas,
        **raw)
    raw_path.chmod(0o644)
    oracle_rows = read_rows(ORACLE_SUMMARY_PATH)
    rows = summary_rows(fractions, ratios, raw, oracle_rows)
    write_summary(args.summary_path, rows)
    tf_rows = build_tf_summary_rows(
        family, raw, args.n_train, ratios, fractions, oracle_rows)
    write_summary(args.tf_summary_path, tf_rows)
    args.config_path.parent.mkdir(parents=True, exist_ok=True)
    args.config_path.write_text(json.dumps(config, indent=2) + '\n')
    args.config_path.chmod(0o644)
    plot_summary(rows, args.figure_path)
    plot_cv_vs_de_mc(rows, oracle_rows, args.comparison_figure_path)
    plot_cv_vs_de_mc(
        rows, oracle_rows, args.tf_comparison_figure_path,
        tf_rows=tf_rows)
    plot_cv_vs_de_mc(
        rows, oracle_rows, args.tf_theory_emphasis_figure_path,
        tf_rows=tf_rows, theory_emphasis=True)
    plot_cv_vs_de_mc(
        rows, oracle_rows, args.tf_native_text_figure_path,
        tf_rows=tf_rows, theory_emphasis=True, plain_text_labels=True)
    logger.info('raw cache: %s', raw_path)
    logger.info('plot-ready summary: %s', args.summary_path)
    logger.info('plot-ready T_F summary: %s', args.tf_summary_path)
    logger.info('figure: %s and PDF counterpart', args.figure_path)
    logger.info(
        'comparison figure: %s and PDF counterpart',
        args.comparison_figure_path)
    logger.info(
        'T_F comparison figure: %s and PDF counterpart',
        args.tf_comparison_figure_path)
    logger.info(
        'T_F theory-emphasis figure: %s and PDF counterpart',
        args.tf_theory_emphasis_figure_path)
    logger.info(
        'T_F native-text figure: %s and PDF counterpart',
        args.tf_native_text_figure_path)


if __name__ == '__main__':
    main()
