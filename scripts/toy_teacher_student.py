"""Toy teacher-student illustration of prediction-control dissociation (Fig. 1, bottom).

A disk teacher ``w*`` on 100x100 van Hateren patches and two *constructed*
students that differ from it only in low-variance directions of the image
covariance:

  w1 = w* + ALPHA1 * unit direction in the mid-low eigen-slice (n-500 .. n-100)
  w2 = w* + ALPHA2 * unit direction in the bottom-100 eigenvectors

Both students predict the teacher almost perfectly on natural patches, yet the
images obtained by accentuating along their own weights (closed form
``I = I0 + (t - w.I0)/||w||^2 * w``) drive the teacher very differently.

This pipeline deliberately uses simpler preprocessing than the main
experiments (per-image min-max normalization, offset -0.15); see docs/DATA.md.

    python scripts/toy_teacher_student.py --source-dir $VANHATEREN_DIR
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_SIZE = 100
ALPHA1, ALPHA2 = 1.0, 100.0
K_MID_LO, K_MID_HI, K_BOT = 500, 100, 100


def load_vanhateren(source_dir, n_patches=12000, n_images=500, seed=42):
    """Random 100x100 patches from ``n_images`` raw .iml images."""
    rng = np.random.RandomState(seed)
    files = sorted(glob.glob(os.path.join(source_dir, 'imk*.iml')))
    if not files:
        raise FileNotFoundError(
            f'No imk*.iml files in {source_dir}; see docs/DATA.md')
    chosen = [files[i] for i in rng.choice(
        len(files), size=min(n_images, len(files)), replace=False)]
    idxs = rng.randint(0, len(chosen), size=n_patches)
    ii = rng.randint(0, 1024 - IMG_SIZE, size=n_patches)
    jj = rng.randint(0, 1536 - IMG_SIZE, size=n_patches)
    patches = np.zeros((n_patches, IMG_SIZE * IMG_SIZE), dtype=np.float32)
    cache = {}
    for p in range(n_patches):
        k = idxs[p]
        if k not in cache:
            img = np.fromfile(chosen[k], dtype='>u2').astype(
                np.float32).reshape(1024, 1536)
            cache[k] = (img - img.min()) / (img.max() - img.min() + 1e-8)
        patches[p] = cache[k][ii[p]:ii[p] + IMG_SIZE,
                              jj[p]:jj[p] + IMG_SIZE].ravel()
    return patches - 0.15


def right_singular_vectors(X):
    """Singular values (descending) and right singular vectors of centered X."""
    Xc = X - X.mean(axis=0, keepdims=True)
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _, S, Vh = torch.linalg.svd(
            torch.from_numpy(Xc).float().to(device), full_matrices=False)
        return S.cpu().numpy(), Vh.cpu().numpy()
    except ImportError:
        _, S, Vh = np.linalg.svd(Xc, full_matrices=False)
        return S, Vh


def disk_teacher(img_size=IMG_SIZE, radius=0.3):
    x = np.linspace(-1, 1, img_size)
    X, Y = np.meshgrid(x, x)
    return ((X ** 2 + Y ** 2) < radius ** 2).astype(np.float32).ravel()


def perturbed_student(w_star, Vh, lo_idx, hi_idx, alpha):
    """w* + alpha * (unit projection of w* onto eigen-slice counted from the bottom)."""
    n_sv = Vh.shape[0]
    V_sub = Vh[n_sv - lo_idx:n_sv - hi_idx].T
    coords = V_sub.T @ w_star
    return w_star + alpha * V_sub @ (coords / np.linalg.norm(coords))


def accentuate(I0, w, target):
    """Minimum-norm image change reaching ``w . I = target``."""
    return I0 + (target - w @ I0) / (w @ w) * w


def r2(pred, truth):
    """Offset-free R^2 = 1 - Var(pred - truth) / Var(truth)."""
    return 1 - np.var(pred - truth) / np.var(truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--source-dir', default=os.environ.get(
        'VANHATEREN_DIR', str(REPO_ROOT / 'data' / 'vanhateren_iml')))
    parser.add_argument('--n-patches', type=int, default=12000)
    parser.add_argument('--n-images', type=int, default=500)
    parser.add_argument('--n-targets', type=int, default=13)
    parser.add_argument('--n-starts', type=int, default=20)
    parser.add_argument('--output', type=Path,
                        default=REPO_ROOT / 'figures' / 'toy' / 'toy_teacher_student.png')
    args = parser.parse_args()

    X = load_vanhateren(args.source_dir, args.n_patches, args.n_images)
    _, Vh = right_singular_vectors(X)
    w_star = disk_teacher()
    students = {
        r'$w_1$ (mid-low PCs)': perturbed_student(w_star, Vh, K_MID_LO, K_MID_HI, ALPHA1),
        r'$w_2$ (bottom PCs)': perturbed_student(w_star, Vh, K_BOT, 0, ALPHA2),
    }

    f_star = X @ w_star
    targets = np.linspace(f_star.mean() - 3 * f_star.std(),
                          f_star.mean() + 3 * f_star.std(), args.n_targets)
    starts = X[np.random.RandomState(7).choice(len(X), args.n_starts, replace=False)]

    fig, axes = plt.subplots(2, len(students), figsize=(4.2 * len(students), 8))
    for col, (name, w) in enumerate(students.items()):
        pred_nat = X @ w
        acc = np.stack([[accentuate(I0, w, t) for t in targets] for I0 in starts])
        teacher_on_acc = acc @ w_star                    # (starts, targets)
        target_grid = np.broadcast_to(targets, teacher_on_acc.shape)
        r2_nat = r2(pred_nat, f_star)
        r2_ctrl = r2(target_grid.ravel(), teacher_on_acc.ravel())
        print(f'{name}: ||w||={np.linalg.norm(w):.2f}  '
              f'R2 natural={r2_nat:.4f}  R2 control={r2_ctrl:.4f}')

        ax = axes[0, col]
        ax.scatter(f_star[::10], pred_nat[::10], s=3, alpha=.4)
        ax.set(title=f'{name}: natural images, $R^2$={r2_nat:.3f}',
               xlabel='teacher response', ylabel='student prediction')
        ax = axes[1, col]
        ax.plot(targets, teacher_on_acc.T, color='C3', alpha=.5, lw=1)
        ax.plot(targets, targets, 'k--', lw=1)
        ax.set(title=f'own accentuation path, $R^2$={r2_ctrl:.3f}',
               xlabel='target (student prediction)', ylabel='teacher response')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print('saved', args.output)


if __name__ == '__main__':
    main()
