"""Dataset loaders: tiny bundled subsamples for CI, real public data on request.

Two datasets, matching the project's two flagship tasks:

  * **PBMC** (peripheral blood mononuclear cells) -- classification & a
    perturbation-style readout. Real data: scanpy's ``pbmc3k`` (10x Genomics).
  * **Pancreas** -- batch integration across sequencing technologies. Real data:
    the human-pancreas cross-batch benchmark used throughout scIB (Luecken et al.,
    2022), pulled from its public Figshare mirror.

Every loader returns an ``AnnData`` with raw counts in ``.layers['counts']`` and
the standard obs columns this package expects: ``cell_type`` (+ ``batch`` for
pancreas, ``condition`` for PBMC).
"""

from __future__ import annotations

from importlib import resources
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

#: Public Figshare mirror of the scIB human-pancreas cross-batch benchmark.
PANCREAS_URL = (
    "https://figshare.com/ndownloader/files/24539828"  # human_pancreas_norm_complexBatch.h5ad
)


def _bundled_path(filename: str):
    return resources.files("scfoundry.data.bundled") / filename


def load_bundled(name: str) -> "AnnData":
    """Load a packaged subsample by short name: 'pbmc' or 'pancreas'."""
    import anndata as ad

    files = {"pbmc": "pbmc_subsample.h5ad", "pancreas": "pancreas_subsample.h5ad"}
    if name not in files:
        raise KeyError(f"no bundled dataset {name!r}; choose from {list(files)}")
    with resources.as_file(_bundled_path(files[name])) as p:
        return ad.read_h5ad(p)


def load_pbmc(bundled: bool = False, n_cells: int | None = None) -> "AnnData":
    """Load a PBMC dataset with ``cell_type`` (and a ``condition`` axis).

    ``bundled=True`` returns the tiny offline subsample (used in tests). Otherwise
    we download scanpy's ``pbmc3k`` raw counts, run the standard tutorial
    preprocessing to get Leiden clusters as ``cell_type`` labels, and keep raw
    counts in ``.layers['counts']`` for count-based models like Geneformer.
    """
    if bundled:
        adata = load_bundled("pbmc")
    else:
        import scanpy as sc

        adata = sc.datasets.pbmc3k()  # raw counts, 2700 cells
        adata.layers["counts"] = adata.X.copy()
        sc.pp.filter_genes(adata, min_cells=3)
        sc.pp.filter_cells(adata, min_genes=200)
        norm = adata.copy()
        sc.pp.normalize_total(norm, target_sum=1e4)
        sc.pp.log1p(norm)
        sc.pp.highly_variable_genes(norm, n_top_genes=2000)
        norm = norm[:, norm.var.highly_variable]
        sc.pp.scale(norm, max_value=10)
        sc.tl.pca(norm, n_comps=30)
        sc.pp.neighbors(norm, n_neighbors=15)
        sc.tl.leiden(norm, resolution=0.5, flavor="igraph", n_iterations=2)
        # Carry labels back onto the full-gene, count-bearing object.
        adata = adata[norm.obs_names].copy()
        adata.obs["cell_type"] = norm.obs["leiden"].astype("category")
    if n_cells is not None and adata.n_obs > n_cells:
        adata = _subsample(adata, n_cells)
    return adata


def load_pancreas(bundled: bool = False, n_cells: int | None = None) -> "AnnData":
    """Load the cross-batch human-pancreas dataset for integration benchmarking.

    ``bundled=True`` returns the offline multi-batch subsample. Otherwise the real
    scIB pancreas benchmark is downloaded (cached by scanpy). Its ``tech`` column
    becomes ``batch`` and ``celltype`` becomes ``cell_type``.
    """
    if bundled:
        adata = load_bundled("pancreas")
    else:
        import scanpy as sc

        adata = sc.read("data/pancreas.h5ad", backup_url=PANCREAS_URL)
        # Normalise the obs schema to scfoundry's conventions.
        rename = {}
        if "tech" in adata.obs:
            rename["tech"] = "batch"
        if "celltype" in adata.obs:
            rename["celltype"] = "cell_type"
        adata.obs = adata.obs.rename(columns=rename)
        if "counts" in adata.layers:
            pass  # already there
    if n_cells is not None and adata.n_obs > n_cells:
        adata = _subsample(adata, n_cells, stratify="batch")
    return adata


def _subsample(adata: "AnnData", n_cells: int, stratify: str | None = None):
    """Deterministic (seeded) subsample, optionally balanced over a column."""
    import numpy as np

    rng = np.random.default_rng(0)
    if stratify and stratify in adata.obs:
        groups = adata.obs[stratify].astype(str).to_numpy()
        per = max(1, n_cells // len(set(groups)))
        idx = []
        for g in sorted(set(groups)):
            members = np.where(groups == g)[0]
            idx.extend(rng.choice(members, min(per, len(members)), replace=False))
        idx = np.array(sorted(idx))
    else:
        idx = np.sort(rng.choice(adata.n_obs, n_cells, replace=False))
    return adata[idx].copy()
