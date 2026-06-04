"""CLI smoke tests via Typer's CliRunner (all on bundled data)."""

from __future__ import annotations

import numpy as np
from typer.testing import CliRunner

from scfoundry.cli import app

runner = CliRunner()


def test_version():
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert "scfoundry" in res.stdout


def test_list_models():
    res = runner.invoke(app, ["list-models"])
    assert res.exit_code == 0
    assert "pca" in res.stdout and "geneformer" in res.stdout


def test_datasets():
    res = runner.invoke(app, ["datasets"])
    assert res.exit_code == 0
    assert "pbmc" in res.stdout and "pancreas" in res.stdout


def test_embed_to_npy(tmp_path):
    out = tmp_path / "emb.npy"
    res = runner.invoke(
        app,
        ["embed", "--model", "pca", "--data", "pbmc", "--bundled",
         "--out", str(out), "--n-latent", "8"],
    )
    assert res.exit_code == 0, res.stdout
    emb = np.load(out)
    assert emb.ndim == 2 and emb.shape[1] <= 8


def test_benchmark_cli(tmp_path):
    res = runner.invoke(
        app,
        ["benchmark", "--models", "pca,random", "--tasks", "classification",
         "--data", "pbmc", "--bundled", "--out", str(tmp_path), "--n-latent", "8"],
    )
    assert res.exit_code == 0, res.stdout
    assert (tmp_path / "results_table.csv").exists()


def test_benchmark_cli_unknown_task():
    res = runner.invoke(
        app,
        ["benchmark", "--tasks", "nonsense", "--data", "pbmc", "--bundled"],
    )
    assert res.exit_code != 0
