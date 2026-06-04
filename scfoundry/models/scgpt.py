"""scGPT adapter.

scGPT (Cui et al., *Nature Methods* 2024) is a generative pretrained transformer
for single-cell data. Unlike Geneformer's rank-value scheme, scGPT tokenises each
cell as ``(gene token, value token)`` pairs, where expression is value-binned, and
is pretrained with a masked / autoregressive value-prediction objective.

This adapter wraps scGPT's own high-level embedding pipeline so we benefit from the
exact preprocessing the authors validated, then hands back a plain matrix through
the standard scfoundry API.

Requirements at call time:
  * ``pip install scfoundry[scgpt]``
  * a downloaded scGPT checkpoint directory (``model_dir``) -- e.g. the
    "whole-human" weights from the scGPT release. Pass it via ``model_dir=...``.
  * ``adata.var`` gene *symbols* in the column scGPT expects (default: var index).

As with Geneformer this is not run in CI (no weights), but the path is real.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import CellEmbeddingModel

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


def _require(pkg: str) -> Any:
    try:
        return __import__(pkg)
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(
            f"ScGPTModel needs '{pkg}'. Install with `pip install scfoundry[scgpt]` "
            "and download an scGPT checkpoint (pass `model_dir=...`)."
        ) from exc


class ScGPTModel(CellEmbeddingModel):
    """Pretrained scGPT encoder behind the scfoundry API."""

    name = "scgpt"
    description = "scGPT: pretrained value-binned transformer (needs [scgpt] extra + weights)"
    is_foundation_model = True

    def __init__(
        self,
        model_dir: str | None = None,
        gene_col: str = "index",
        batch_size: int = 64,
        max_length: int = 1200,
        n_latent: int | None = None,
        random_state: int = 0,
    ):
        super().__init__(n_latent=n_latent or 512, random_state=random_state)
        self.model_dir = model_dir
        self.gene_col = gene_col
        self.batch_size = batch_size
        self.max_length = max_length

    def _embed(self, adata: "AnnData") -> np.ndarray:
        if self.model_dir is None:
            raise ValueError(
                "ScGPTModel requires `model_dir=...` pointing at a downloaded scGPT "
                "checkpoint directory (config + vocab + weights)."
            )
        scgpt = _require("scgpt")
        # scGPT exposes a one-call embedding helper that handles tokenisation,
        # value binning, batching and pooling internally and writes obsm['X_scGPT'].
        from scgpt.tasks import embed_data  # type: ignore

        out = embed_data(
            adata,
            model_dir=self.model_dir,
            gene_col=self.gene_col,
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_new_adata=True,
        )
        emb = np.asarray(out.obsm["X_scGPT"], dtype=np.float32)
        self.n_latent = emb.shape[1]
        return emb

    def finetune(self, adata: "AnnData", task: Any) -> "ScGPTModel":
        """Backbone fine-tuning uses scGPT's own training pipeline.

        Full scGPT fine-tuning (cell-type annotation head, masked-value objective)
        is driven by the authors' config/data machinery rather than a generic loop.
        For a fair, lightweight comparison the classification task in scfoundry adds
        a trainable head on top of frozen scGPT embeddings (a linear probe). For a
        full backbone fine-tune, follow scGPT's annotation tutorial and load the
        resulting checkpoint via ``model_dir``.
        """
        raise NotImplementedError(
            "Full scGPT backbone fine-tuning runs through scGPT's own trainer; see "
            "the scGPT cell-type-annotation tutorial, then point ScGPTModel at the "
            "fine-tuned `model_dir`. scfoundry's classification task can still "
            "linear-probe the frozen embeddings for an honest comparison."
        )
