# Data and reproduction guide

## 1. What ships with the repository

No images are needed for the theory, the synthetic validations or the
linear-feature (prediction-null rotation) experiments. They use only

| File | Content |
| --- | --- |
| `tables/vanhateren_disk_teacher_spectrum.npz` | `eigenvalues` (10,000) of the natural-image patch covariance, `beta_proj` (10,000) = disk teacher projected on its eigenvectors, pool sizes and transform label |
| `tables/vanhateren_*_summary.csv`, `tables/vanhateren_top500_*.csv` | Plot-ready summaries of the linear-feature experiments |
| `tables/vanhateren_fixed_vs_cv_summary.csv` | Fixed vs. cross-validated penalty on natural images, 100 trials × 26 noise levels |
| `tables/vanhateren_landscape/` | Configuration, selected cuts and integrity report of the full landscape run |
| `tables/r2_peer_validation_summary.csv`, `cv_selected_r2_summary.csv`, `powerlaw_teacher_*`, `sigma_sweep_*` | Synthetic validations |
| `tables/ridge_*`, `iso_error_geometry_contours.csv` | Two-dimensional geometry figures |
| `notebooks/outputs/pixel_ridge/*/` | Small tables read by the pixel-ridge selection scripts |

Per-trial arrays and full landscape surfaces (about 6 GB in total) are not
versioned; the scripts below regenerate them.

## 2. Storage variables

| Variable | Used for | Default |
| --- | --- | --- |
| `VANHATEREN_DIR` | Directory with the extracted `imk*.iml` files | `data/vanhateren_iml` |
| `STORE_DIR` | Root for bulk per-trial caches; files go to `$STORE_DIR/Projects/AccentuationPredRMT/` | none, required by experiments that write raw trials |
| `FFHQ_ZIP` | Optional FFHQ 256-pixel archive for the FFHQ variant of the disk-teacher experiment | `data/ffhq256-images-only.zip` |

`--plot-only` runs never need `STORE_DIR`. `data/` and `logs/` are git-ignored.

## 3. Van Hateren natural images

The experiments use the uncalibrated van Hateren natural-image database
(van Hateren & van der Schaaf, 1998): 4,167 `.iml` files, 1024 × 1536 pixels,
16-bit big-endian luminance, 3,145,728 bytes each. Image numbers run from 1 to
4212 with 45 numbers absent.

Download the archive (about 9 GB) from a public mirror and extract it with the
checker, which validates file names, sizes and CRCs and writes a manifest:

```bash
mkdir -p data && curl -L -o data/vanhateren_iml.zip https://pirsquared.org/research/vhatdb/full/vanhateren_iml.zip
```

```bash
python scripts/prepare_vanhateren_download.py --archive data/vanhateren_iml.zip --output data/vanhateren_iml
```

```bash
export VANHATEREN_DIR=$PWD/data/vanhateren_iml
```

The database is distributed by its authors for research use; cite the original
paper when using it.

### Preprocessing (main experiments)

Implemented in `scripts/validate_vanhateren_disk_teacher.py`
(`load_vanhateren_image`, `stage_vanhateren_uint8`, `compute_population_spectrum`):

1. Each image is mapped to `round(255 · log(1+L) / log 65536) / 255`, i.e. log
   luminance quantized to eight bits.
2. 4,000 source images are chosen at random (seed 20260818). A **training
   pool** of 2,000 patches takes one 100 × 100 crop from each of 2,000 images;
   a **population pool** of 20,000 patches takes ten crops from each of the
   other 2,000 images. The pools share no photograph, and one crop per training
   image keeps the training samples independent.
3. The population pool is centered and its covariance diagonalized on a GPU
   (single precision), giving `eigenvalues` and the eigenbasis used for
   `beta_proj`.
4. The teacher is the indicator of a centered disk of radius 0.3 on the
   `[-1, 1]²` grid (692 pixels).

Staging writes `vanhateren_log_gray_100px_22000_uint8.npy` (220 MB) plus a
`.meta.npz` file into the scratch directory. Expected values after step 3:
`Tr Σ = 46.9`, `s₁ = 30.7`, `s_d = 2.0e-6`, teacher signal variance
`S = 1736.34`.

The toy example (`scripts/toy_teacher_student.py`) deliberately uses a simpler
pipeline: 500 images (seed 42), 12,000 random patches, per-image min–max
normalization and an offset of −0.15.

## 4. Running the experiments

Commands are run from the repository root after `pip install -e .`.

### Synthetic validation (CPU, seconds to minutes)

```bash
python scripts/validate_ridge_error_formula.py --d 100 --n 200 --lam 0.1 --sigma 0.5
```

```bash
python scripts/validate_accentuation_error.py --d 50 --lam 0.05 --sigma 0.5
```

```bash
python scripts/validate_r2_peer_review.py
```

```bash
python scripts/validate_cv_selected_r2.py
```

`validate_powerlaw_teacher_alignment.py` additionally needs `STORE_DIR` for its
per-case cache. Each of these accepts `--plot-only`.

### Two-dimensional geometry (CPU, seconds)

```bash
python scripts/plot_iso_error_geometry.py
```

```bash
python scripts/plot_ridge_paths_in_geometry.py
```

### Linear feature maps and prediction-null rotations (CPU, minutes)

These use Gaussian feature designs with the shipped spectrum, `n = 1000`,
`d = 10,000`, and need `STORE_DIR` only to save raw trials.

```bash
python scripts/validate_vanhateren_top_pc_tail_rotations.py
```

```bash
python scripts/validate_vanhateren_top500_empirical_cv.py
```

```bash
python scripts/validate_vanhateren_p500_null_families.py
```

```bash
python scripts/validate_vanhateren_null_rotations.py
```

`validate_vanhateren_p500_null_families.py` reuses the raw trials of
`validate_vanhateren_top_pc_tail_rotations.py`, and
`analyze_vanhateren_null_rotation_gap.py` those of
`validate_vanhateren_null_rotations.py`, so run them in this order.
`plot_vanhateren_top500_final.py` and `plot_vanhateren_null_givens_paper.py`
draw the paper panels from the summary tables.

### Pixel-space ridge on natural images (CUDA GPU)

Stage the patches, compute the population spectrum and run the fixed vs.
cross-validated comparison (100 paired trials, 26 noise levels):

```bash
python scripts/validate_vanhateren_disk_teacher.py --source-dir $VANHATEREN_DIR --scratch-dir $STORE_DIR/vanhateren_work
```

Add `--stage-only` to stop after writing the patch cache, or
`--force-spectrum` to recompute `tables/vanhateren_disk_teacher_spectrum.npz`.

Full noise × regularization landscape (114 noise levels × 478 penalties, 100
paired trials). `--work` must contain the staged
`vanhateren_log_gray_100px_22000_uint8.npy`; results go to `<work>/landscape_v1`.
Ridge-path coefficients are reused exactly across noise levels, so the run
takes about one GPU-minute on an H100 plus the Gaussian surrogate:

```bash
python -m scripts.vanhateren_landscape --work $STORE_DIR/vanhateren_work --archive $STORE_DIR/vanhateren_work/landscape_v1
```

```bash
python scripts/plot_vanhateren_final_composite.py --data $STORE_DIR/vanhateren_work/landscape_v1 --out figures/vanhateren_landscape
```

```bash
python scripts/plot_vanhateren_supp_landscapes.py --data $STORE_DIR/vanhateren_work/landscape_v1
```

The array schema of the landscape output (`coordinates.npz`, `theory.npz`,
`mc_summary.npz`, `mc_loocv.npz`, `selected_cuts.csv`, …) is recorded in
`tables/vanhateren_landscape/config.json`. All grid arrays are indexed
`[noise, penalty]`; raw Monte Carlo arrays `[trial, noise, penalty]`. Errors
are normalized by `S`; the weight error is not.

Penalty selection along the noise axis (fixed, prediction-selected,
control-selected, and scikit-learn `RidgeCV`):

```bash
python -m scripts.run_vanhateren_selection_estimation --source-dir $VANHATEREN_DIR --work-dir $STORE_DIR/vanhateren_work
```

```bash
python -m scripts.run_vanhateren_sklearn_cv --work $STORE_DIR/vanhateren_work
```

```bash
python -m scripts.extend_vanhateren_evaluations --plot-only --show-sklearn-cv
```

The last command needs no images: it redraws the supplementary figure from
`notebooks/outputs/pixel_ridge/vanhateren_selection_estimation/`.

### Toy teacher–student example

```bash
python scripts/toy_teacher_student.py --source-dir $VANHATEREN_DIR
```

Uses a GPU for the 12,000 × 10,000 SVD when available and falls back to CPU.

## 5. Neuronal data and encoding models

The neuronal recordings (five macaques, 25 sites), the 969-image encoding set,
the ten fitted encoding models and the synthesized control stimuli come from
the closed-loop neural-control study cited in the paper and are released with
that study. They are not redistributed here. `nonlinear/` provides the
estimators applied to those models; given any encoder `f` and a PCA + ridge
readout, `geometry.batched_pc_gradient_power` returns the input-gradient power
of each feature PC and `geometry.trace_contributions` the resulting trace at
the effective regularization κ.

## 6. Determinism

All experiments are seeded (seeds are CLI arguments with the paper's values as
defaults) and log a timing pilot with an ETA before the full run. Monte Carlo
results agree with the shipped tables up to floating-point and BLAS/GPU
differences.
