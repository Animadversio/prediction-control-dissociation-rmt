"""Pairwise smoothed-gradient trace estimators; no network or I/O dependencies."""
import numpy as np
from scipy.optimize import brentq


def ridge_population_map(train, alpha):
    """Empirical covariance proxy, ddof=1 to match the existing self pipeline."""
    z = np.asarray(train, dtype=np.float64)
    z = z-z.mean(0)
    n = len(z)
    c = z.T @ z/(n-1)
    s, u = np.linalg.eigh(c)
    if s.min() < -1e-9*max(s.max(), 1):
        raise ValueError('Covariance is not PSD')
    s = np.maximum(s, 0)
    lam = float(alpha)/n
    if lam <= 0:
        raise ValueError('Positive fixed ridge required')
    fun = lambda k: lam/k+np.sum(s/(s+k))/n-1
    k = brentq(fun, lam, lam+s.sum()/n+1, xtol=1e-13)
    r = (u/(s+k)) @ u.T
    p = r @ z.T/np.sqrt(n-1)
    off = np.linalg.norm(c-np.diag(np.diag(c)))/max(np.linalg.norm(c), 1e-30)
    return p, dict(kappa=k, covariance_offdiag_fraction=off, n_train=n)


def pair_trace_pseudovalues(embeddings, gram):
    """Unbiased cross Stein U-statistic, including signed jackknife pseudovalues.

    embeddings[i,r,:] = delta_phi_i[r,:] R_i Z_i.T / (tau sqrt(n-1)).
    Rows of all Z_i MUST be the same stimuli in the same order. All models
    MUST share the same Gaussian perturbation directions.
    """
    w = np.asarray(embeddings, dtype=np.float64)
    m, count, _ = w.shape
    if count < 3 or gram.shape != (count, count):
        raise ValueError('Need >=3 aligned probes and square direction Gram')
    if not np.isfinite(w).all() or not np.isfinite(gram).all():
        raise ValueError('Nonfinite probe data')
    k = np.array(gram, dtype=np.float64, copy=True)
    np.fill_diagonal(k, 0)
    if not np.allclose(k, k.T):
        raise ValueError('Direction Gram is not symmetric')
    kw = (k @ w.transpose(1, 0, 2).reshape(count, -1)).reshape(count, m, -1).transpose(1, 0, 2)
    row = np.einsum('irn,jrn->rij', w, kw, optimize=True)
    total = row.sum(0)
    total = (total+total.T)/2
    pseudo = (row+row.transpose(0, 2, 1)-total[None]/(count-1))/(count-2)
    estimate = total/(count*(count-1))
    if not np.allclose(pseudo.mean(0), estimate, rtol=1e-8, atol=1e-9):
        raise AssertionError('Jackknife identity failed')
    return estimate, pseudo.std(0, ddof=1)/np.sqrt(count)


def preprocessing_key(config):
    """Conservative equality check; retains resize/crop order, strips addresses."""
    import re
    text = config['preprocessing'].split('Normalize(')[0]
    text = re.sub(r' at 0x[0-9a-f]+', '', text)
    text = text.replace('_convert_image_to_rgb', '_convert_to_rgb')
    text = re.sub(r'\n\)\s*$', '', text)
    return text.strip()
