"""Geneformer adapter.

Geneformer (Theodoris et al., *Nature* 2023) is a BERT-style transformer
pretrained on ~30M single cells with a *rank-value encoding*: each cell is turned
into the ordered list of its genes, ranked by expression normalised against that
gene's median expression across the pretraining corpus. The model never sees raw
counts -- only the rank order -- which makes it robust to depth and platform.

This adapter reproduces that tokenisation and exposes the standard scfoundry API:

    GeneformerModel().embed(adata)            # mean-pooled cell embeddings
    GeneformerModel().finetune(adata, task)   # backbone fine-tune for a label

The heavy bits (``transformers`` + the pretrained weights + Geneformer's gene
median / token dictionaries) load lazily. If they are missing we raise a precise,
actionable error instead of failing at import time. Nothing here is exercised in
CI -- the bundled tests use the ``random`` stand-in -- but the code paths are real
and run once the optional dependencies and an Ensembl-id'd AnnData are present.

Requirements at call time:
  * ``pip install scfoundry[geneformer]``
  * ``adata.var`` must carry Ensembl gene IDs (set ``ensembl_col`` or use the index)
  * raw counts in ``adata.X`` (rank-value encoding expects counts, not log data)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import CellEmbeddingModel
from ..preprocessing import to_dense

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

#: Default pretrained checkpoint on the Hugging Face Hub.
DEFAULT_CHECKPOINT = "ctheodoris/Geneformer"


def _require(pkg: str) -> Any:
    try:
        return __import__(pkg)
    except ImportError as exc:  # pragma: no cover - depends on optional deps
        raise ImportError(
            f"GeneformerModel needs '{pkg}'. Install the extra with "
            "`pip install scfoundry[geneformer]` (this also pulls the Geneformer "
            "package and its gene/token dictionaries)."
        ) from exc


class GeneformerModel(CellEmbeddingModel):
    """Pretrained Geneformer encoder behind the scfoundry API."""

    name = "geneformer"
    description = "Geneformer: pretrained rank-value transformer (needs [geneformer] extra)"
    is_foundation_model = True

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        input_size: int = 2048,
        ensembl_col: str | None = None,
        batch_size: int = 16,
        device: str | None = None,
        n_latent: int | None = None,
        random_state: int = 0,
    ):
        # n_latent is fixed by the backbone's hidden size; we fill it after load.
        super().__init__(n_latent=n_latent or 256, random_state=random_state)
        self.checkpoint = checkpoint
        self.input_size = input_size
        self.ensembl_col = ensembl_col
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._gene_median: dict[str, float] | None = None
        self._token_dict: dict[str, int] | None = None

    # -- dictionary / model loading -------------------------------------------
    def _load_dictionaries(self) -> None:
        """Load Geneformer's gene-median and Ensembl->token dictionaries."""
        if self._gene_median is not None:
            return
        import pickle
        from importlib import resources

        gf = _require("geneformer")
        # Geneformer ships these pickles inside its package data.
        base = resources.files(gf.__name__)
        try:
            with (base / "gene_median_dictionary.pkl").open("rb") as fh:
                self._gene_median = pickle.load(fh)
            with (base / "token_dictionary.pkl").open("rb") as fh:
                self._token_dict = pickle.load(fh)
        except (FileNotFoundError, AttributeError) as exc:  # pragma: no cover
            raise FileNotFoundError(
                "Could not locate Geneformer's gene_median_dictionary.pkl / "
                "token_dictionary.pkl inside the installed geneformer package. "
                "Pass them explicitly or reinstall geneformer."
            ) from exc

    def _load_model(self):
        if self._model is not None:
            return self._model
        torch = _require("torch")
        transformers = _require("transformers")
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = transformers.AutoModel.from_pretrained(self.checkpoint)
        model.eval().to(self.device)
        self.n_latent = model.config.hidden_size
        self._model = model
        return model

    # -- rank-value tokenisation ----------------------------------------------
    def _ensembl_ids(self, adata: "AnnData") -> np.ndarray:
        if self.ensembl_col and self.ensembl_col in adata.var:
            return adata.var[self.ensembl_col].astype(str).to_numpy()
        return adata.var_names.astype(str).to_numpy()

    def _tokenize(self, adata: "AnnData") -> list[list[int]]:
        """Turn each cell into a truncated list of gene token ids by rank-value."""
        self._load_dictionaries()
        assert self._gene_median is not None and self._token_dict is not None

        ens = self._ensembl_ids(adata)
        # Map each column to its median + token, keeping only genes Geneformer knows.
        keep, medians, tokens = [], [], []
        for j, g in enumerate(ens):
            if g in self._gene_median and g in self._token_dict:
                keep.append(j)
                medians.append(self._gene_median[g])
                tokens.append(self._token_dict[g])
        if not keep:
            raise ValueError(
                "None of adata's genes matched Geneformer's vocabulary. Ensure "
                "adata.var carries Ensembl gene IDs (set `ensembl_col=...`)."
            )
        keep = np.asarray(keep)
        medians = np.asarray(medians, dtype=np.float32)
        tokens = np.asarray(tokens)

        X = to_dense(adata.X)[:, keep]
        libsize = X.sum(axis=1, keepdims=True)
        libsize[libsize == 0] = 1.0
        # Geneformer normalisation: (count/library * 1e4) / gene_median, then rank.
        norm = (X / libsize * 1e4) / medians

        out = []
        for row in norm:
            nz = np.nonzero(row)[0]
            order = nz[np.argsort(row[nz])[::-1]][: self.input_size]
            out.append(tokens[order].tolist())
        return out

    def _forward_pool(self, token_lists: list[list[int]]) -> np.ndarray:
        """Run batches through the backbone and mean-pool over real tokens."""
        import torch

        model = self._load_model()
        pad_id = (self._token_dict or {}).get("<pad>", 0)
        embs = []
        for s in range(0, len(token_lists), self.batch_size):
            batch = token_lists[s : s + self.batch_size]
            maxlen = max(len(t) for t in batch)
            ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
            for i, t in enumerate(batch):
                ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
                mask[i, : len(t)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=mask)
            h = out.last_hidden_state
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            embs.append(pooled.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)

    def _embed(self, adata: "AnnData") -> np.ndarray:
        return self._forward_pool(self._tokenize(adata))

    # -- fine-tuning -----------------------------------------------------------
    def finetune(self, adata: "AnnData", task: Any) -> "GeneformerModel":
        """Fine-tune the backbone for a labelled cell-type task.

        Trains ``AutoModelForSequenceClassification`` on rank-value tokens with the
        task's ``label_key``. After fine-tuning, :meth:`embed` uses the adapted
        encoder, so downstream embeddings reflect the task. Requires a GPU for any
        realistic dataset; on CPU keep ``epochs`` and cell counts tiny.
        """
        torch = _require("torch")
        transformers = _require("transformers")
        label_key = getattr(task, "label_key", "cell_type")
        if label_key not in adata.obs:
            raise KeyError(f"finetune needs adata.obs[{label_key!r}] for labels")

        labels = adata.obs[label_key].astype("category")
        y = torch.tensor(labels.cat.codes.to_numpy(), dtype=torch.long)
        tokens = self._tokenize(adata)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        clf = transformers.AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint, num_labels=len(labels.cat.categories)
        ).to(self.device)
        opt = torch.optim.AdamW(clf.parameters(), lr=getattr(task, "lr", 5e-5))
        pad_id = (self._token_dict or {}).get("<pad>", 0)
        epochs = getattr(task, "finetune_epochs", 1)

        clf.train()
        for _ in range(epochs):
            for s in range(0, len(tokens), self.batch_size):
                batch = tokens[s : s + self.batch_size]
                yb = y[s : s + self.batch_size].to(self.device)
                maxlen = max(len(t) for t in batch)
                ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for i, t in enumerate(batch):
                    ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
                    mask[i, : len(t)] = 1
                out = clf(
                    input_ids=ids.to(self.device),
                    attention_mask=mask.to(self.device),
                    labels=yb,
                )
                opt.zero_grad()
                out.loss.backward()
                opt.step()
        # Swap in the fine-tuned encoder for subsequent .embed() calls.
        self._model = clf.base_model
        self._model.eval()
        self._fitted = True
        return self
