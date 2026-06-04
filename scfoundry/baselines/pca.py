"""PCA-on-HVGs: the workhorse baseline every method must beat.

Pipeline: library-size normalise -> log1p -> select highly-variable genes ->
z-score -> truncated PCA. This is the de-facto standard linear embedding for
scRNA-seq and is shockingly hard to beat on within-dataset tasks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..base import CellEmbeddingModel
from ..preprocessing import normalize_log1p, select_hvgs

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


class PCAModel(CellEmbeddingModel):
    """Truncated PCA on the top highly-variable genes.

    Fitting learns the HVG set, the scaler, and the PCA loadings so the *same*
    transform can be re-applied to held-out cells -- important for honest
    train/test splits in the classification task.
    """

    name = "pca"
    description = "PCA on highly-variable genes (classical linear baseline)"
    is_foundation_model = False

    def __init__(self, n_latent: int = 50, n_hvgs: int = 2000, random_state: int = 0):
        super().__init__(n_latent=n_latent, random_state=random_state)
        self.n_hvgs = n_hvgs
        self._hvg_idx: np.ndarray | None = None
        self._scaler: StandardScaler | None = None
        self._pca: PCA | None = None

    def fit(self, adata: "AnnData") -> "PCAModel":
        L = normalize_log1p(adata)
        self._hvg_idx = select_hvgs(adata, n_top=self.n_hvgs, log_matrix=L)
        X = L[:, self._hvg_idx]
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        n_comp = min(self.n_latent, Xs.shape[1], max(1, Xs.shape[0] - 1))
        self._pca = PCA(n_components=n_comp, random_state=self.random_state).fit(Xs)
        self._fitted = True
        return self

    def _transform(self, adata: "AnnData") -> np.ndarray:
        assert self._hvg_idx is not None and self._scaler is not None
        assert self._pca is not None
        L = normalize_log1p(adata)
        X = L[:, self._hvg_idx]
        return self._pca.transform(self._scaler.transform(X))

    def _embed(self, adata: "AnnData") -> np.ndarray:
        if not self._fitted:
            self.fit(adata)
        return self._transform(adata)
