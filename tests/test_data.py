"""Bundled data loaders and preprocessing helpers."""

from __future__ import annotations

import numpy as np

from scfoundry.data import load_bundled, load_pancreas, load_pbmc
from scfoundry.preprocessing import looks_like_counts, normalize_log1p, select_hvgs


def test_bundled_pbmc_schema(pbmc):
    assert "cell_type" in pbmc.obs
    assert "condition" in pbmc.obs
    assert pbmc.n_obs > 0 and pbmc.n_vars > 0
    assert set(pbmc.obs["condition"].unique()) == {"control", "stim"}


def test_bundled_pancreas_schema(pancreas):
    assert "cell_type" in pancreas.obs
    assert "batch" in pancreas.obs
    assert pancreas.obs["batch"].nunique() >= 2


def test_load_bundled_subsample_cap():
    a = load_pbmc(bundled=True, n_cells=100)
    assert a.n_obs == 100


def test_load_bundled_unknown_raises():
    import pytest

    with pytest.raises(KeyError):
        load_bundled("nope")


def test_looks_like_counts(pbmc):
    assert looks_like_counts(pbmc.X)
    logged = normalize_log1p(pbmc)
    assert not looks_like_counts(logged)


def test_normalize_log1p_no_mutation(pbmc):
    before = pbmc.X.copy()
    _ = normalize_log1p(pbmc)
    np.testing.assert_array_equal(np.asarray(before.todense()) if hasattr(before, "todense") else before,
                                  pbmc.X if not hasattr(pbmc.X, "todense") else np.asarray(pbmc.X.todense()))


def test_select_hvgs_count_and_uniqueness(pbmc):
    idx = select_hvgs(pbmc, n_top=50)
    assert len(idx) == 50
    assert len(set(idx.tolist())) == 50
    assert idx.max() < pbmc.n_vars
