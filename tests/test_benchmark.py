"""Benchmark harness: tables, persistence, embedding reuse, error isolation."""

from __future__ import annotations

import numpy as np
import pytest

from scfoundry import Benchmark, get_model
from scfoundry.base import CellEmbeddingModel
from scfoundry.tasks import CellTypeClassification, PerturbationDirection


def test_benchmark_runs_and_tabulates(pbmc):
    bench = Benchmark(
        models=["pca", "vae", "random"],
        tasks=[CellTypeClassification(), PerturbationDirection()],
        n_latent=8,
    )
    res = bench.run(pbmc, dataset="pbmc", verbose=False)
    table = res.table()
    assert set(table.index) == {"pca", "vae", "random"}
    assert table.shape == (3, 2)  # 3 models x 2 tasks
    assert not res.errors
    # Every model embedded exactly once and got timed.
    assert set(res.timings) == {"pca", "vae", "random"}


def test_benchmark_long_form(pbmc):
    bench = Benchmark(["pca"], [CellTypeClassification()], n_latent=8)
    long = bench.run(pbmc, verbose=False).to_long()
    assert {"model", "task", "metric", "value", "is_primary"} <= set(long.columns)
    assert long["is_primary"].sum() == 1


def test_benchmark_save(tmp_path, pbmc):
    bench = Benchmark(["pca", "random"], [CellTypeClassification()], n_latent=8)
    out = bench.run(pbmc, verbose=False).save(tmp_path)
    assert (out / "results_long.csv").exists()
    assert (out / "results_table.csv").exists()
    assert (out / "results_table.md").exists()


def test_failing_model_is_isolated(pbmc):
    class Exploding(CellEmbeddingModel):
        name = "boom"

        def _embed(self, adata):
            raise RuntimeError("kaboom")

    bench = Benchmark([Exploding(), get_model("pca", n_latent=8)],
                      [CellTypeClassification()])
    res = bench.run(pbmc, verbose=False)
    # PCA still produced a result; the exploding model was recorded as an error.
    assert "pca" in res.table().index
    assert any(e["model"] == "boom" for e in res.errors)


def test_embedding_reused_across_tasks(pbmc, monkeypatch):
    """A model should be embedded once even with multiple tasks."""
    calls = {"n": 0}
    pca = get_model("pca", n_latent=8)
    orig = pca._embed

    def counting(adata):
        calls["n"] += 1
        return orig(adata)

    monkeypatch.setattr(pca, "_embed", counting)
    Benchmark([pca], [CellTypeClassification(), PerturbationDirection()]).run(
        pbmc, verbose=False
    )
    assert calls["n"] == 1


def test_empty_models_or_tasks_rejected():
    with pytest.raises(ValueError):
        Benchmark([], [CellTypeClassification()])
    with pytest.raises(ValueError):
        Benchmark(["pca"], [])
