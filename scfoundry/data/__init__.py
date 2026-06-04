"""Data loaders and bundled subsamples.

    from scfoundry.data import load_pbmc, load_pancreas
    adata = load_pbmc(bundled=True)     # tiny, offline, for tests / quick-start
    adata = load_pbmc()                 # real pbmc3k download
"""

from __future__ import annotations

from .loaders import (
    PANCREAS_URL,
    load_bundled,
    load_pancreas,
    load_pbmc,
)

__all__ = ["load_pbmc", "load_pancreas", "load_bundled", "PANCREAS_URL"]
