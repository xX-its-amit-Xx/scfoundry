"""Shared pytest fixtures. Everything runs on the tiny bundled subsamples so the
suite is fast and fully offline."""

from __future__ import annotations

import warnings

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def pbmc():
    from scfoundry.data import load_pbmc

    return load_pbmc(bundled=True)


@pytest.fixture(scope="session")
def pancreas():
    from scfoundry.data import load_pancreas

    return load_pancreas(bundled=True)
