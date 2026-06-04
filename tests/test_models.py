"""Model registry + baseline/adapter behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from scfoundry import available_models, get_model
from scfoundry.base import CellEmbeddingModel, EmbeddingResult


def test_registry_lists_builtins():
    models = available_models()
    for name in ["pca", "vae", "random", "geneformer", "scgpt"]:
        assert name in models
        assert models[name]  # non-empty description


def test_get_unknown_model_raises():
    with pytest.raises(KeyError):
        get_model("definitely-not-a-model")


@pytest.mark.parametrize("name", ["pca", "vae", "random"])
def test_baseline_embed_shape_and_alignment(name, pbmc):
    model = get_model(name, n_latent=8)
    result = model.embed(pbmc)
    assert isinstance(result, EmbeddingResult)
    assert result.embedding.shape[0] == pbmc.n_obs
    assert result.embedding.shape[1] <= 8 or name == "vae"
    assert np.isfinite(result.embedding).all()
    assert result.embedding.dtype == np.float32


def test_pca_is_deterministic(pbmc):
    a = get_model("pca", n_latent=8).embed(pbmc).embedding
    b = get_model("pca", n_latent=8).embed(pbmc).embedding
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_random_model_is_seeded(pbmc):
    a = get_model("random", n_latent=8, random_state=0).embed(pbmc).embedding
    b = get_model("random", n_latent=8, random_state=0).embed(pbmc).embedding
    c = get_model("random", n_latent=8, random_state=1).embed(pbmc).embedding
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, c)


def test_embed_into_writes_obsm(pbmc):
    model = get_model("pca", n_latent=8)
    out = model.embed_into(pbmc.copy(), key="X_scfoundry")
    assert "X_scfoundry" in out.obsm
    assert out.obsm["X_scfoundry"].shape[0] == pbmc.n_obs


def test_pca_transform_generalises_to_new_cells(pbmc):
    """Fitting once, the same loadings must transform a held-out slice."""
    model = get_model("pca", n_latent=8).fit(pbmc)
    sub = pbmc[:50].copy()
    emb_sub = model.embed(sub).embedding
    emb_full = model.embed(pbmc).embedding
    np.testing.assert_allclose(emb_sub, emb_full[:50], rtol=1e-4, atol=1e-4)


def test_embed_validates_row_count(pbmc):
    class Broken(CellEmbeddingModel):
        name = "broken"

        def _embed(self, adata):
            return np.zeros((adata.n_obs + 1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="row-aligned"):
        Broken().embed(pbmc)


def test_foundation_adapters_fail_cleanly_without_backends(pbmc):
    """Geneformer/scGPT should raise an informative error, not crash on import."""
    gf = get_model("geneformer")
    with pytest.raises((ImportError, ValueError, FileNotFoundError)):
        gf.embed(pbmc)
    sg = get_model("scgpt")  # no model_dir -> ValueError before any heavy import
    with pytest.raises((ImportError, ValueError)):
        sg.embed(pbmc)
