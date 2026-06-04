"""Deterministic synthetic scRNA-seq generator for the bundled CI datasets.

These are **not** real biology -- they are small, seeded, structurally-realistic
count matrices used so the test suite and the quick-start run offline in seconds.
Real loaders (``load_pbmc``, ``load_pancreas``) download genuine public data.

The generator produces cell-type-specific marker programs on a negative-binomial
count model, with optional multiplicative *batch* effects and an additive
*perturbation* shift, so the classification / integration / perturbation tasks all
have honest signal to find.
"""

from __future__ import annotations

import numpy as np


def _make_counts(
    rng: np.random.Generator,
    n_cells: int,
    n_genes: int,
    n_types: int,
    marker_frac: float = 0.05,
    marker_strength: float = 1.2,
    dispersion: float = 1.0,
):
    """Return (counts, cell_type_codes).

    Each cell type over-expresses a small, *randomly scattered* set of marker
    genes (not a contiguous block) on top of a shared baseline -- the signal is a
    sparse minority of genes buried in noise. That sparsity is deliberate: it
    keeps the data non-trivial, so a structured embedding (PCA/VAE) clearly beats
    the random-projection sanity rail instead of everything saturating at 1.0.
    """
    cell_types = rng.integers(0, n_types, size=n_cells)
    base = rng.normal(0.5, 0.5, size=n_genes)
    n_marker = max(1, int(n_genes * marker_frac))
    type_means = np.tile(base, (n_types, 1))
    for t in range(n_types):
        markers = rng.choice(n_genes, n_marker, replace=False)
        type_means[t, markers] += marker_strength
    mu = np.exp(type_means[cell_types])  # (n_cells, n_genes)
    # NB sampling via gamma-poisson mixture (mean mu, dispersion controls noise).
    gamma = rng.gamma(shape=dispersion, scale=mu / dispersion)
    counts = rng.poisson(gamma).astype(np.float32)
    return counts, cell_types


def make_pbmc_like(
    n_cells: int = 400,
    n_genes: int = 1000,
    n_types: int = 5,
    seed: int = 0,
):
    """Single-batch labelled dataset with a control/stim perturbation axis."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(seed)
    counts, types = _make_counts(rng, n_cells, n_genes, n_types, marker_strength=1.0)

    # Perturbation: 'stim' cells get a moderate additive program on a shared,
    # scattered gene set -- recoverable but not trivial.
    condition = rng.choice(["control", "stim"], size=n_cells, p=[0.5, 0.5])
    n_pert = n_genes // 20
    pert_genes = rng.choice(n_genes, n_pert, replace=False)
    stim_mask = condition == "stim"
    counts[np.ix_(stim_mask, pert_genes)] += rng.poisson(
        4.0, size=(int(stim_mask.sum()), n_pert)
    ).astype(np.float32)

    type_names = [f"celltype_{i}" for i in range(n_types)]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([type_names[t] for t in types]),
            "condition": pd.Categorical(condition),
        }
    )
    var = pd.DataFrame(index=[f"GENE{i:04d}" for i in range(n_genes)])
    a = ad.AnnData(X=counts, obs=obs, var=var)
    a.obs_names = [f"pbmc_cell_{i}" for i in range(n_cells)]
    a.layers["counts"] = counts.copy()
    return a


def make_pancreas_like(
    n_cells: int = 600,
    n_genes: int = 1000,
    n_types: int = 5,
    n_batches: int = 3,
    batch_strength: float = 0.6,
    seed: int = 1,
):
    """Multi-batch labelled dataset: same cell types measured on 3 'techs'.

    Cell-type signal is strong (so biology is well-defined and *should* be
    preserved through integration) while a moderate per-batch effect provides a
    real confound to remove.
    """
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(seed)
    counts, types = _make_counts(rng, n_cells, n_genes, n_types, marker_strength=2.5)

    # Batch effect: each batch scales gene expression by a per-batch random factor
    # (a confound the integration task must remove without erasing cell type).
    batches = rng.integers(0, n_batches, size=n_cells)
    batch_factor = np.exp(rng.normal(0, batch_strength, size=(n_batches, n_genes)))
    counts = counts * batch_factor[batches]
    counts = rng.poisson(np.clip(counts, 0, None)).astype(np.float32)

    type_names = [f"celltype_{i}" for i in range(n_types)]
    batch_names = [f"tech_{i}" for i in range(n_batches)]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([type_names[t] for t in types]),
            "batch": pd.Categorical([batch_names[b] for b in batches]),
        }
    )
    var = pd.DataFrame(index=[f"GENE{i:04d}" for i in range(n_genes)])
    a = ad.AnnData(X=counts, obs=obs, var=var)
    a.obs_names = [f"panc_cell_{i}" for i in range(n_cells)]
    a.layers["counts"] = counts.copy()
    return a
