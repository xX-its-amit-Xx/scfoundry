"""Plotting helpers -- chiefly the side-by-side UMAP comparison of embeddings.

The README figure answers the visual half of "is the LLM worth it?": lay each
model's embedding next to the others, coloured by cell type, and let the reader
see whether the foundation model actually organises biology more cleanly than PCA.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .base import CellEmbeddingModel, get_model

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


def compute_umap(emb: np.ndarray, random_state: int = 0, n_neighbors: int = 15):
    """2-D UMAP of an embedding (small, deterministic, no scanpy round-trip)."""
    import umap

    n_neighbors = int(min(n_neighbors, max(2, emb.shape[0] - 1)))
    reducer = umap.UMAP(
        n_neighbors=n_neighbors, random_state=random_state, min_dist=0.3
    )
    return reducer.fit_transform(emb)


def compare_embeddings(
    adata: "AnnData",
    models: Sequence[str | CellEmbeddingModel],
    color: str = "cell_type",
    out_path: str | Path | None = None,
    n_latent: int = 50,
    random_state: int = 0,
    point_size: int = 6,
):
    """Grid of UMAPs, one panel per model, coloured by ``adata.obs[color]``.

    Returns the matplotlib ``Figure``. If ``out_path`` is given the figure is also
    saved there. Models that fail to embed get an annotated empty panel rather than
    breaking the whole figure.
    """
    import matplotlib.pyplot as plt

    specs = list(models)
    n = len(specs)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows), squeeze=False
    )

    labels = (
        adata.obs[color].astype(str).to_numpy()
        if color in adata.obs
        else np.zeros(adata.n_obs, dtype=str)
    )
    classes = sorted(set(labels))
    cmap = plt.get_cmap("tab20")
    color_for = {c: cmap(i % 20) for i, c in enumerate(classes)}

    for ax_i, spec in enumerate(specs):
        ax = axes[ax_i // ncols][ax_i % ncols]
        model = spec if isinstance(spec, CellEmbeddingModel) else get_model(
            spec, n_latent=n_latent, random_state=random_state
        )
        try:
            emb = model.embed(adata).embedding
            xy = compute_umap(emb, random_state=random_state)
            for c in classes:
                m = labels == c
                ax.scatter(
                    xy[m, 0], xy[m, 1], s=point_size, color=color_for[c],
                    label=c, linewidths=0,
                )
            ax.set_title(model.name, fontsize=12, fontweight="bold")
        except Exception as exc:  # noqa: BLE001
            ax.text(0.5, 0.5, f"{model.name}\nfailed:\n{exc}", ha="center",
                    va="center", fontsize=8, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide any unused panels.
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    # Single shared legend.
    if classes:
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", color=color_for[c],
                       label=c, markersize=6)
            for c in classes
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=min(len(classes), 6),
            fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02),
        )
    fig.suptitle(f"Embedding comparison (UMAP, coloured by {color})", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))

    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
