"""Classical, non-pretrained baselines that implement the same model API.

These exist so the headline question -- *is the foundation model worth it?* -- has
an honest answer. A foundation model only earns its keep if it beats a competent
PCA and a small VAE, not a strawman. Importing this package registers:

    "pca"  -> PCAModel       (PCA on highly-variable genes)
    "vae"  -> VAEModel       (scVI-style negative-binomial VAE)
"""

from __future__ import annotations

from ..base import register_model
from .pca import PCAModel
from .vae import VAEModel

register_model("pca", PCAModel, PCAModel.description)
register_model("vae", VAEModel, VAEModel.description)

__all__ = ["PCAModel", "VAEModel"]
