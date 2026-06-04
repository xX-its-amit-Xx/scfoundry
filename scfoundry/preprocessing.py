"""Small, dependency-light preprocessing helpers shared across backends.

These wrap the handful of scanpy/numpy steps that every baseline needs so the
behaviour (and the random seeds) is identical no matter which model calls them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


def to_dense(x) -> np.ndarray:
    """Return a dense float32 ndarray from a dense or sparse matrix."""
    if sp.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def looks_like_counts(x, sample: int = 2000) -> bool:
    """Heuristic: are these raw integer-ish counts (vs already normalised)?

    We check a small random-free slice for non-negativity and near-integrality.
    Used so loaders/baselines don't double-normalise data that's already logged.
    """
    block = x[:sample] if x.shape[0] > sample else x
    block = to_dense(block)
    if block.size == 0:
        return False
    if block.min() < 0:
        return False
    frac = block - np.floor(block)
    return float(np.mean(frac < 1e-6)) > 0.99


def normalize_log1p(adata: "AnnData", target_sum: float = 1e4) -> np.ndarray:
    """Library-size normalise to ``target_sum`` then ``log1p``.

    Returns a dense matrix and does **not** mutate ``adata``. If the matrix does
    not look like counts we assume it is already normalised and just densify it,
    which keeps us from logging twice.
    """
    X = adata.X
    if not looks_like_counts(X):
        return to_dense(X)
    X = to_dense(X)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X = X / libsize * target_sum
    return np.log1p(X)


def select_hvgs(
    adata: "AnnData", n_top: int = 2000, log_matrix: np.ndarray | None = None
) -> np.ndarray:
    """Return indices of the ``n_top`` most variable genes (by log-space variance).

    A deliberately simple, deterministic HVG rule (dispersion-free) so the PCA
    baseline is reproducible across scanpy versions. Pass ``log_matrix`` to reuse
    an already-normalised matrix.
    """
    L = normalize_log1p(adata) if log_matrix is None else log_matrix
    n_top = min(n_top, L.shape[1])
    var = L.var(axis=0)
    return np.argsort(var)[::-1][:n_top]
