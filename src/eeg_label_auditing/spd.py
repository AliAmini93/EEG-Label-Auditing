"""Symmetric positive-definite matrix utilities (own implementation; numpy/scipy only).

All functions take stacks of SPD matrices of shape (n, c, c), float64.
"""

from __future__ import annotations

import numpy as np


def _fn(mats: np.ndarray, f) -> np.ndarray:
    """Apply a scalar function to the eigenvalues of symmetric matrices."""
    w, v = np.linalg.eigh(mats)
    return (v * f(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def sqrtm(m):
    return _fn(m, np.sqrt)


def invsqrtm(m):
    return _fn(m, lambda w: 1.0 / np.sqrt(w))


def logm(m):
    return _fn(m, np.log)


def expm(m):
    return _fn(m, np.exp)


def karcher_mean(covs: np.ndarray, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Affine-invariant Riemannian (Karcher) mean by the fixed-point iteration, from the arithmetic mean."""
    covs = np.asarray(covs, dtype=np.float64)
    m = covs.mean(axis=0)
    for _ in range(max_iter):
        s, si = sqrtm(m), invsqrtm(m)
        t = logm(si @ covs @ si).mean(axis=0)
        m = s @ expm(t) @ s
        m = 0.5 * (m + m.T)
        if np.linalg.norm(t) < tol:
            break
    return m


def whiten(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    si = invsqrtm(ref)
    return si @ np.asarray(covs, dtype=np.float64) @ si


def tangent(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Tangent vectors at ref: upper triangle of log(ref^-1/2 C ref^-1/2), off-diagonals scaled by sqrt(2)."""
    s = logm(whiten(covs, ref))
    c = s.shape[-1]
    iu = np.triu_indices(c)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return s[:, iu[0], iu[1]] * coef


def dist2_to(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Squared affine-invariant distance of each matrix to ref."""
    w = np.linalg.eigvalsh(whiten(covs, ref))
    return (np.log(w) ** 2).sum(axis=-1)


def csp_filters(c_a: np.ndarray, c_b: np.ndarray, n_each: int = 3) -> np.ndarray:
    """CSP filters (columns) from two class-mean covariances: n_each from each end of the spectrum."""
    from scipy.linalg import eigh

    w, v = eigh(c_a, c_a + c_b)
    order = np.argsort(w)
    pick = np.concatenate([order[:n_each], order[-n_each:]])
    return v[:, pick]


def csp_logvar(covs: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """Normalised log-variance of spatially filtered signals, computed from covariances."""
    var = np.einsum("ck,ncd,dk->nk", filters, np.asarray(covs, dtype=np.float64), filters)
    return np.log(var / var.sum(axis=1, keepdims=True))
