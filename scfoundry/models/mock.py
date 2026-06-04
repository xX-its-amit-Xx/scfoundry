"""A deterministic 'foundation model' stand-in.

This is **not** a real model. It exists so the whole harness -- benchmark,
tasks, CLI, plotting -- can be exercised end to end in CI without downloading
gigabytes of transformer weights. It produces a stable, structure-aware
embedding: a random-but-fixed linear projection of the log-normalised
expression. Because the projection is seeded, results are reproducible, and
because it is a (random) linear map of real expression it carries *some* signal,
so task numbers come out sane rather than at chance.

Use it as the sanity rail: if a real adapter does worse than ``random`` on a
within-dataset task, something is wrong with the adapter, not the biology.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..base import CellEmbeddingModel
from ..preprocessing import normalize_log1p

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


class RandomEmbeddingModel(CellEmbeddingModel):
    """Seeded random linear projection of log-normalised expression."""

    name = "random"
    description = "Deterministic random-projection stand-in (CI sanity rail, not a real model)"
    is_foundation_model = True  # it stands in for one in the harness

    def __init__(self, n_latent: int = 50, random_state: int = 0):
        super().__init__(n_latent=n_latent, random_state=random_state)
        self._proj: np.ndarray | None = None

    def fit(self, adata: "AnnData") -> "RandomEmbeddingModel":
        rng = np.random.default_rng(self.random_state)
        self._proj = rng.standard_normal((adata.n_vars, self.n_latent)).astype(
            np.float32
        ) / np.sqrt(adata.n_vars)
        self._fitted = True
        return self

    def _embed(self, adata: "AnnData") -> np.ndarray:
        if not self._fitted or self._proj is None:
            self.fit(adata)
        assert self._proj is not None
        L = normalize_log1p(adata)
        return L @ self._proj
