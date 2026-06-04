"""Foundation-model adapters (and a deterministic stand-in for CI).

Each adapter hides a single-cell language model's bespoke tokenisation and
preprocessing behind the common ``embed``/``finetune`` API. The heavy backends
(``transformers``, ``geneformer``, ``scgpt``) are imported lazily so that
``import scfoundry`` stays cheap and works even when they are not installed.

Registered names:
    "geneformer" -> GeneformerModel   (needs `pip install scfoundry[geneformer]`)
    "scgpt"      -> ScGPTModel         (needs `pip install scfoundry[scgpt]`)
    "random"     -> RandomEmbeddingModel (deterministic; used in tests/CI)
"""

from __future__ import annotations

from ..base import register_model
from .geneformer import GeneformerModel
from .mock import RandomEmbeddingModel
from .scgpt import ScGPTModel

register_model("geneformer", GeneformerModel, GeneformerModel.description)
register_model("scgpt", ScGPTModel, ScGPTModel.description)
register_model("random", RandomEmbeddingModel, RandomEmbeddingModel.description)

__all__ = ["GeneformerModel", "ScGPTModel", "RandomEmbeddingModel"]
