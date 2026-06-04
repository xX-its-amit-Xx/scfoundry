"""scfoundry: a unified, honest harness for single-cell foundation models.

The package exposes one small API for *every* embedding source -- whether it is a
pretrained single-cell language model (Geneformer, scGPT) or a classical baseline
(PCA on highly-variable genes, an scVI-style VAE):

    >>> import scanpy as sc
    >>> from scfoundry import get_model
    >>> adata = sc.read_h5ad("pbmc.h5ad")
    >>> model = get_model("pca")
    >>> emb = model.embed(adata)            # -> np.ndarray  (n_cells, n_latent)
    >>> model.embed_into(adata)             # -> adata.obsm["X_scfoundry"]

Then run any model through any downstream task with the benchmark harness:

    >>> from scfoundry import Benchmark
    >>> from scfoundry.tasks import CellTypeClassification
    >>> bench = Benchmark(models=["pca", "vae"], tasks=[CellTypeClassification()])
    >>> table = bench.run(adata)            # -> pandas.DataFrame

The guiding question of the whole project is the one in the README title:
*is the foundation model actually worth it?*  scfoundry is built to answer that
honestly -- the classical baselines are first-class citizens, not strawmen.
"""

from __future__ import annotations

from .base import (
    CellEmbeddingModel,
    EmbeddingResult,
    available_models,
    get_model,
    register_model,
)
from .benchmark import Benchmark, BenchmarkResult

__all__ = [
    "CellEmbeddingModel",
    "EmbeddingResult",
    "Benchmark",
    "BenchmarkResult",
    "get_model",
    "register_model",
    "available_models",
    "__version__",
]

__version__ = "0.1.0"
