# Prediction–control dissociation: an RMT theory of ridge regression

Code accompanying the paper

> **When Good Brain Predictors Make Bad Brain Controllers: A Regression Theory of Prediction–Control Dissociation**
>
> Binxu Wang, Jacob S. Prince, Margaret S. Livingstone, Talia Konkle, Cengiz Pehlevan. ICLR 2027.

A ridge model that predicts responses well on natural inputs can still fail when
its own gradient is used to *control* the response (feature accentuation). This
repository contains the random-matrix-theory (RMT) deterministic equivalents
that quantify this gap, and the numerical experiments that validate them on
synthetic spectra and on natural images.

## What is here

```
rmt_core/      Core library: deterministic equivalents and Monte Carlo
scripts/       Numerical experiments and figure scripts (one per analysis)
nonlinear/     Gradient-geometry estimators for nonlinear encoders
tables/        Small plot-ready results and the natural-image spectrum
notebooks/     Interactive demos and replot notebooks
tests/         Unit tests (run in seconds on a CPU)
docs/DATA.md   How to obtain the data and rerun each experiment
```

### Core RMT machinery (`rmt_core/`)

| Module | Content |
| --- | --- |
| `kappa_lib.py` | Effective regularization κ(λ): Marchenko–Pastur fixed point, path solver, `SpectrumKappa` |
| `ridge_theory_lib.py` | Per-PC three-term weight error, generalization error/R², accentuation alignment, error, R² and ratio corrections, peer-review error/R² |
| `feature_theory_lib.py` | Ridge on a linear feature map; pixel-space gradient geometry and DE-selected penalty |
| `simulation_lib.py`, `gpu_simulation_lib.py` | Gaussian-design Monte Carlo (CPU / GPU), paired and cross-validated variants |
| `spectrum_lib.py`, `teacher_lib.py` | Isotropic, power-law and van Hateren spectra; teachers with controlled spectral alignment |

For ridge `β̂ = (XᵀX + nλI)⁻¹Xᵀy` with `x ~ N(0, Σ)` and `y = β*ᵀx + σε`, the
per-PC squared error is

```
E[(uₖᵀ(β̂ − β*))²] ≍  κ²/(λₖ+κ)² · (β*ᵀuₖ)²             overshrinkage bias
                    + κ²λₖ/(λₖ+κ)² · C_sig /(n − df₂)     finite-sample signal
                    + σ²λₖ/(λₖ+κ)² / (n − df₂)            finite-sample noise
```

Prediction weights these errors by `λₖ`; control along the student's own weight
does not, giving `E_acc ≍ (β*ᵀΣβ*)(1 − R)²` with `R = E[β̂ᵀβ*]/E[β̂ᵀβ̂]`.

```python
import numpy as np
from rmt_core import (powerlaw_spectrum, compute_kappa_from_lambda,
                      generalization_r2_theory, accentuation_r2_theory)

d, n, lam, sigma = 500, 1000, 1e-2, 0.5
s, U = powerlaw_spectrum(d, alpha=1.0)
beta = np.ones(d) / np.sqrt(d)          # teacher in the PC basis
kappa = compute_kappa_from_lambda(lam, s, d / n)
print(generalization_r2_theory(s, beta, kappa, sigma, n))
print(accentuation_r2_theory(s, beta, kappa, sigma, n))
```

## Installation

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

Python ≥ 3.10 with NumPy, SciPy, pandas, scikit-learn, Matplotlib and PyTorch.
The paper used Python 3.10, PyTorch 2.4, NumPy 2.0, SciPy 1.14, pandas 2.2 and
scikit-learn 1.6. Only the full-pixel natural-image runs need a CUDA GPU.

## Reproducing the experiments

Scripts are run from the repository root. Most support `--plot-only`, which
redraws the figure from the shipped table in `tables/` without recomputing.
Figures are written under `figures/`. Data access, storage variables and run
times are described in [docs/DATA.md](docs/DATA.md).

| Paper item | Script | Needs |
| --- | --- | --- |
| Fig. 1 (bottom): toy teacher–student | `scripts/toy_teacher_student.py` | van Hateren images |
| Fig. 2, supp.: equal-error geometry and ridge paths | `scripts/plot_iso_error_geometry.py`, `scripts/plot_ridge_paths_in_geometry.py` | nothing |
| Fig. 3, supp.: pixel-ridge noise × regularization landscape | `scripts/vanhateren_landscape.py` → `scripts/plot_vanhateren_final_composite.py`, `scripts/plot_vanhateren_supp_landscapes.py` | van Hateren images, GPU |
| Supp.: fixed vs. prediction- vs. control-selected penalty | `scripts/run_vanhateren_selection_estimation.py`, `scripts/run_vanhateren_sklearn_cv.py`, `scripts/extend_vanhateren_evaluations.py` | van Hateren images, GPU (replot: nothing) |
| Fig. 4, supp.: top-PC → tail prediction-null rotation | `scripts/validate_vanhateren_top_pc_tail_rotations.py`, `scripts/plot_vanhateren_top500_final.py` | shipped spectrum |
| Supp.: held-out empirical-CV robustness | `scripts/validate_vanhateren_top500_empirical_cv.py` | shipped spectrum |
| Supp.: random prediction-null maps (p = 500) | `scripts/validate_vanhateren_p500_null_families.py` | shipped spectrum |
| Supp.: single-row rotation (p = 16) | `scripts/validate_vanhateren_null_rotations.py`, `scripts/analyze_vanhateren_null_rotation_gap.py`, `scripts/plot_vanhateren_null_givens_paper.py` | shipped spectrum |
| Synthetic validation of the deterministic equivalents | `scripts/validate_ridge_error_formula.py`, `validate_accentuation_error.py`, `validate_r2_peer_review.py`, `validate_cv_selected_r2.py`, `validate_powerlaw_teacher_alignment.py`, `validate_sigma_sweep.py`, `validate_large_d.py` | nothing |
| Fig. 5: gradient-geometry diagnostic (estimators only) | `nonlinear/geometry.py`, `peer_geometry.py`, `forward_noise.py` | see below |

Quick checks that run in seconds:

```bash
python scripts/validate_ridge_error_formula.py --d 100 --n 200 --lam 0.1 --sigma 0.5
```

```bash
python scripts/validate_r2_peer_review.py --plot-only
```

```bash
python scripts/validate_vanhateren_top_pc_tail_rotations.py --plot-only
```

`tables/vanhateren_disk_teacher_spectrum.npz` holds the eigenvalues of the
10,000-dimensional natural-image covariance and the disk teacher's projections
onto its eigenvectors. Every deterministic equivalent and every Gaussian-design
experiment in the paper can be recomputed from this file alone; the raw images
are needed only for the natural-image Monte Carlo.

### Notebooks

- `theory_validation_demo.ipynb`: theory vs. Monte Carlo for the per-PC error.
- `iso_error_geometry_explorer.ipynb`, `ridge_paths_geometry_explorer.ipynb`: interactive two-dimensional geometry.
- `top_pc_rotation_replot.ipynb`, `top_pc_rotation_experiment.ipynb`: prediction-null rotation, replot and recompute.
- `pixel_ridge_noise_experiment.ipynb`, `vanhateren_selection_vs_estimation.ipynb`: penalty selection in pixel space.

### Neuronal data and nonlinear encoders

The neuronal recordings, the ten fitted encoding models and the synthesized
control stimuli belong to the closed-loop control study the paper builds on and
are distributed with that study, not here. `nonlinear/` contains the
model-agnostic estimators used for the gradient-geometry diagnostic (per-PC
input-gradient power from batched vector–Jacobian products, trace
contributions, peer-pair traces, forward-noise statistics) together with their
tests, so the diagnostic can be applied to any differentiable encoder.

## Citation

```bibtex
@inproceedings{wang2027prediction,
  title     = {When Good Brain Predictors Make Bad Brain Controllers:
               A Regression Theory of Prediction--Control Dissociation},
  author    = {Wang, Binxu and Prince, Jacob S. and Livingstone, Margaret S.
               and Konkle, Talia and Pehlevan, Cengiz},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE).
