"""Core abstractions: the model ABC, a result container, and a name registry.

Everything in scfoundry -- a 100M-parameter transformer or a 30-line PCA -- speaks
the same interface defined here:

    model.embed(adata) -> np.ndarray
    model.embed_into(adata, key=...) -> AnnData   (writes adata.obsm[key])
    model.finetune(adata, task) -> CellEmbeddingModel

`finetune` is optional. Classical baselines that cannot be "fine-tuned" simply
fall back to a re-`fit`, which is the honest analogue: they get to see the task's
training data too, so comparisons are fair.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from anndata import AnnData

#: Default key under which embeddings are written into ``adata.obsm``.
DEFAULT_OBSM_KEY = "X_scfoundry"


@dataclass
class EmbeddingResult:
    """The output of :meth:`CellEmbeddingModel.embed`, with provenance.

    ``embedding`` is always ``(n_cells, n_latent)`` and row-aligned to the input
    ``adata.obs``. The metadata makes a result self-describing so a saved
    benchmark can be reproduced without re-reading the calling code.
    """

    embedding: np.ndarray
    model_name: str
    n_cells: int
    n_latent: int
    meta: dict[str, Any] = field(default_factory=dict)

    def __array__(self, dtype=None) -> np.ndarray:  # lets np.asarray(result) work
        return self.embedding if dtype is None else self.embedding.astype(dtype)

    def __post_init__(self) -> None:
        if self.embedding.ndim != 2:
            raise ValueError(
                f"embedding must be 2-D (n_cells, n_latent); got shape "
                f"{self.embedding.shape}"
            )


class CellEmbeddingModel(abc.ABC):
    """Abstract base class for anything that turns cells into a vector.

    Subclasses must implement :meth:`_embed`. They may override :meth:`finetune`
    to do something smarter than the default (re-fit on the task's data).

    The public :meth:`embed` wraps ``_embed`` with validation so every backend
    returns a clean, row-aligned float32 matrix regardless of how it was produced.
    """

    #: Short, stable identifier used by the registry and the CLI (e.g. "pca").
    name: str = "base"
    #: Human-facing one-liner shown in ``scfoundry list-models``.
    description: str = ""
    #: True for pretrained single-cell language models; False for baselines.
    is_foundation_model: bool = False

    def __init__(self, n_latent: int = 50, random_state: int = 0, **kwargs: Any):
        self.n_latent = n_latent
        self.random_state = random_state
        self._fitted = False
        # Stash any extra backend-specific kwargs without forcing every subclass
        # to redeclare them.
        self._extra = kwargs

    # -- the one method subclasses must provide ----------------------------------
    @abc.abstractmethod
    def _embed(self, adata: "AnnData") -> np.ndarray:
        """Return the raw ``(n_cells, n_latent)`` embedding for ``adata``."""
        raise NotImplementedError

    # -- public API --------------------------------------------------------------
    def fit(self, adata: "AnnData") -> "CellEmbeddingModel":
        """Optional unsupervised fit. Many models fit lazily inside ``_embed``.

        Returns ``self`` so calls chain. The default marks the model fitted; a
        backend that learns parameters (PCA, VAE) overrides this.
        """
        self._fitted = True
        return self

    def embed(self, adata: "AnnData") -> EmbeddingResult:
        """Embed ``adata`` and return a validated :class:`EmbeddingResult`."""
        emb = np.asarray(self._embed(adata), dtype=np.float32)
        if emb.shape[0] != adata.n_obs:
            raise ValueError(
                f"{type(self).__name__}._embed returned {emb.shape[0]} rows for "
                f"{adata.n_obs} cells; embeddings must be row-aligned to adata.obs"
            )
        if not np.isfinite(emb).all():
            n_bad = int((~np.isfinite(emb)).sum())
            raise ValueError(
                f"{type(self).__name__} produced {n_bad} non-finite embedding "
                "values; refusing to return a corrupt result"
            )
        return EmbeddingResult(
            embedding=emb,
            model_name=self.name,
            n_cells=emb.shape[0],
            n_latent=emb.shape[1],
            meta={"is_foundation_model": self.is_foundation_model, **self._extra},
        )

    def embed_into(
        self, adata: "AnnData", key: str = DEFAULT_OBSM_KEY, copy: bool = False
    ) -> "AnnData":
        """anndata-native convenience: write the embedding into ``adata.obsm[key]``.

        This is the bonus integration with scanpy -- after calling it you can do
        ``sc.pp.neighbors(adata, use_rep="X_scfoundry")`` and the rest of a normal
        scanpy workflow drops straight on top.
        """
        out = adata.copy() if copy else adata
        out.obsm[key] = self.embed(out).embedding
        return out

    def finetune(self, adata: "AnnData", task: Any) -> "CellEmbeddingModel":
        """Adapt the model to a downstream ``task``.

        The default implementation simply (re-)fits on the supplied data, which is
        the honest baseline behaviour: the model is allowed to learn from the
        task's training cells, exactly as a fine-tuned transformer would. Backends
        that support real gradient-based fine-tuning override this.
        """
        return self.fit(adata)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r}, n_latent={self.n_latent})"


# ---------------------------------------------------------------------------
# Registry: map short names -> factory callables, so the CLI and Benchmark can
# spin up a model from a string. Adapters register themselves on import.
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, Callable[..., CellEmbeddingModel]] = {}
_DESCRIPTIONS: dict[str, str] = {}


def register_model(
    name: str,
    factory: Callable[..., CellEmbeddingModel],
    description: str = "",
    overwrite: bool = False,
) -> None:
    """Register ``factory`` under ``name`` so ``get_model(name)`` can build it."""
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"model {name!r} is already registered")
    _REGISTRY[name] = factory
    _DESCRIPTIONS[name] = description


def get_model(name: str, **kwargs: Any) -> CellEmbeddingModel:
    """Instantiate a registered model by name, forwarding ``kwargs`` to it."""
    _ensure_builtins_loaded()
    if name not in _REGISTRY:
        opts = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"unknown model {name!r}; available: {opts}")
    return _REGISTRY[name](**kwargs)


def available_models() -> dict[str, str]:
    """Return ``{name: description}`` for every registered model."""
    _ensure_builtins_loaded()
    return dict(sorted(_DESCRIPTIONS.items()))


_BUILTINS_LOADED = False


def _ensure_builtins_loaded() -> None:
    """Import the built-in adapters/baselines once, so they self-register.

    Done lazily (rather than at package import) to keep ``import scfoundry`` cheap
    and to avoid importing torch before the user actually needs a model.
    """
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    # Importing these modules triggers their register_model(...) calls.
    from . import baselines  # noqa: F401
    from . import models  # noqa: F401
