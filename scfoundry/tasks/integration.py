"""Batch integration: are batches mixed while biology is preserved?

A good integration embeds the *same* cell type from *different* batches together,
without smearing distinct cell types into each other. We score both halves of that
trade-off with standard scIB-style metrics, implemented here directly so the
package has no extra heavy dependency:

  * iLISI  -- inverse Simpson index over **batch** labels in a kNN graph. Higher =
              better batch mixing (ranges 1..#batches).
  * cLISI  -- the same over **cell-type** labels. *Lower* = better biology
              preservation (ideally ~1: neighbourhoods are one cell type).
  * kBET   -- acceptance rate of a chi-square test that local batch composition
              matches the global. Higher = better mixing.
  * ASW_batch / ASW_celltype -- silhouette by batch (lower better) and by cell type
              (higher better).

The headline ``integration_score`` blends mixing and preservation into one number
in [0, 1] so models can be ranked, but all components are reported for honesty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from .base import Task, TaskResult

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

    from ..base import CellEmbeddingModel


def _lisi(emb: np.ndarray, labels: np.ndarray, perplexity: int = 30) -> float:
    """Mean inverse-Simpson index of ``labels`` over each cell's neighbourhood.

    A value near 1 means neighbourhoods are dominated by a single label; near the
    number of labels means they are evenly mixed. We use simple kNN membership
    (k = 3*perplexity) which is a faithful, fast stand-in for the Gaussian-kernel
    LISI and monotonic with it.
    """
    n = emb.shape[0]
    k = int(min(max(10, 3 * perplexity), n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, idx = nn.kneighbors(emb)
    idx = idx[:, 1:]  # drop self

    codes, _ = _as_codes(labels)
    scores = np.empty(n)
    for i in range(n):
        neigh = codes[idx[i]]
        counts = np.bincount(neigh)
        p = counts / counts.sum()
        scores[i] = 1.0 / np.sum(p**2)  # inverse Simpson
    return float(scores.mean())


def _as_codes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, codes = np.unique(labels, return_inverse=True)
    return codes, uniq


def _kbet_acceptance(
    emb: np.ndarray,
    batch: np.ndarray,
    k: int = 50,
    alpha: float = 0.05,
    n_repeat: int = 1500,
    random_state: int = 0,
) -> float:
    """Fraction of sampled neighbourhoods whose batch mix matches the global one.

    For each sampled cell we chi-square test observed vs expected batch counts in
    its k-NN; we 'accept' (well mixed) when p > alpha. Returns the acceptance rate
    (1 - kBET rejection rate); higher is better.
    """
    n = emb.shape[0]
    codes, uniq = _as_codes(batch)
    global_freq = np.bincount(codes, minlength=len(uniq)) / n
    k = int(min(k, n - 1))
    if len(uniq) < 2 or k < len(uniq):
        return float("nan")

    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    rng = np.random.default_rng(random_state)
    sample = rng.choice(n, size=int(min(n_repeat, n)), replace=False)
    _, idx = nn.kneighbors(emb[sample])
    idx = idx[:, 1:]

    dof = len(uniq) - 1
    expected = global_freq * k
    accept = 0
    for row in idx:
        observed = np.bincount(codes[row], minlength=len(uniq))
        stat = np.sum((observed - expected) ** 2 / np.clip(expected, 1e-8, None))
        pval = 1.0 - chi2.cdf(stat, dof)
        if pval > alpha:
            accept += 1
    return float(accept / len(idx))


class BatchIntegration(Task):
    """Score how well an embedding mixes batches without erasing cell types."""

    name = "integration"
    primary_metric = "integration_score"
    higher_is_better = True

    def __init__(
        self,
        batch_key: str = "batch",
        label_key: str | None = "cell_type",
        perplexity: int = 30,
        random_state: int = 0,
    ):
        self.batch_key = batch_key
        self.label_key = label_key
        self.perplexity = perplexity
        self.random_state = random_state

    def run(self, model: "CellEmbeddingModel", adata: "AnnData") -> TaskResult:
        if self.batch_key not in adata.obs:
            raise KeyError(f"integration needs adata.obs[{self.batch_key!r}]")
        emb = model.embed(adata).embedding
        batch = adata.obs[self.batch_key].astype(str).to_numpy()
        n_batches = len(np.unique(batch))

        ilisi = _lisi(emb, batch, self.perplexity)
        kbet = _kbet_acceptance(emb, batch, random_state=self.random_state)
        # Normalise iLISI to [0,1]: 1 batch -> 0, perfectly mixed -> 1.
        ilisi_norm = (ilisi - 1.0) / max(n_batches - 1, 1)
        asw_batch = self._silhouette(emb, batch)
        # Lower batch-silhouette is better mixing -> turn into a [0,1] reward.
        asw_batch_reward = 1.0 - (asw_batch + 1.0) / 2.0

        metrics: dict[str, float] = {
            "iLISI": ilisi,
            "iLISI_norm": float(np.clip(ilisi_norm, 0, 1)),
            "kBET_acceptance": kbet,
            "ASW_batch": asw_batch,
        }

        # Biology-preservation half, only if we have cell-type labels.
        bio_component = None
        if self.label_key and self.label_key in adata.obs:
            label = adata.obs[self.label_key].astype(str).to_numpy()
            clisi = _lisi(emb, label, self.perplexity)
            n_types = len(np.unique(label))
            # cLISI near 1 is good; map to [0,1] reward (1 = pure neighbourhoods).
            clisi_reward = 1.0 - (clisi - 1.0) / max(n_types - 1, 1)
            asw_ct = self._silhouette(emb, label)
            asw_ct_reward = (asw_ct + 1.0) / 2.0
            metrics.update(
                {
                    "cLISI": clisi,
                    "cLISI_reward": float(np.clip(clisi_reward, 0, 1)),
                    "ASW_celltype": asw_ct,
                }
            )
            bio_component = float(np.mean([clisi_reward, asw_ct_reward]))

        # Mixing reward: average of the normalised mixing metrics we could compute.
        mixing_parts = [metrics["iLISI_norm"], asw_batch_reward]
        if not np.isnan(kbet):
            mixing_parts.append(kbet)
        mixing = float(np.mean(mixing_parts))

        if bio_component is None:
            score = mixing  # no labels -> mixing is all we can judge
        else:
            # scIB-style 60/40 blend of bio-conservation and batch-removal.
            score = 0.6 * bio_component + 0.4 * mixing
        metrics["integration_score"] = float(np.clip(score, 0, 1))

        return self._result(
            model, metrics, batch_key=self.batch_key, n_batches=n_batches
        )

    def _silhouette(self, emb: np.ndarray, labels: np.ndarray) -> float:
        if len(np.unique(labels)) < 2:
            return float("nan")
        # Subsample for speed on large data; deterministic.
        n = emb.shape[0]
        if n > 4000:
            rng = np.random.default_rng(self.random_state)
            sel = rng.choice(n, 4000, replace=False)
            emb, labels = emb[sel], labels[sel]
        try:
            return float(silhouette_score(emb, labels))
        except ValueError:  # pragma: no cover - degenerate labelling
            return float("nan")
