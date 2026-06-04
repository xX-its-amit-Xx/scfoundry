"""The honest benchmark harness: every model through every task, into one table.

Design goals:
  * **Fair** -- each model embeds a dataset exactly once; that single embedding is
    reused across all tasks (so a slow transformer isn't re-run per task, and every
    task scores the identical representation).
  * **Robust** -- if a model can't run (missing weights, optional dep), the cell
    becomes an explicit error rather than crashing the whole sweep.
  * **Legible** -- results come back as a tidy pandas DataFrame, a wide
    primary-metric table, and a Markdown rendering ready to paste into a README.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np
import pandas as pd

from .base import CellEmbeddingModel, get_model
from .tasks.base import Task, TaskResult

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


class _PrecomputedModel(CellEmbeddingModel):
    """Wraps an already-computed embedding so tasks reuse it verbatim."""

    is_foundation_model = False

    def __init__(self, name: str, embedding: np.ndarray, source: CellEmbeddingModel):
        super().__init__(n_latent=embedding.shape[1])
        self.name = name
        self.description = source.description
        self.is_foundation_model = source.is_foundation_model
        self._embedding = embedding
        self._fitted = True

    def _embed(self, adata: "AnnData") -> np.ndarray:
        if adata.n_obs != self._embedding.shape[0]:
            raise ValueError(
                "cached embedding row count does not match adata; a task must not "
                "subset cells before embedding"
            )
        return self._embedding


@dataclass
class BenchmarkResult:
    """Collected :class:`TaskResult`s plus convenient table views."""

    results: list[TaskResult]
    dataset: str = "dataset"
    errors: list[dict] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    def to_long(self) -> pd.DataFrame:
        """One row per (model, task, metric)."""
        rows = []
        for r in self.results:
            for metric, value in r.metrics.items():
                rows.append(
                    {
                        "dataset": self.dataset,
                        "model": r.model_name,
                        "task": r.task_name,
                        "metric": metric,
                        "value": value,
                        "is_primary": metric == r.primary_metric,
                    }
                )
        return pd.DataFrame(rows)

    def table(self) -> pd.DataFrame:
        """Wide table: rows = models, columns = each task's primary metric."""
        rows: dict[str, dict[str, float]] = {}
        cols: dict[str, str] = {}
        for r in self.results:
            col = f"{r.task_name} ({r.primary_metric})"
            cols[r.task_name] = col
            rows.setdefault(r.model_name, {})[col] = round(r.score, 4)
        df = pd.DataFrame(rows).T
        # Stable, readable ordering.
        df = df.reindex(columns=[cols[t] for t in dict.fromkeys(cols)])
        df.index.name = "model"
        return df

    def to_markdown(self) -> str:
        df = self.table().reset_index()
        try:
            return df.to_markdown(index=False)
        except ImportError:  # tabulate not installed
            return df.to_string(index=False)

    def save(self, out_dir: str | Path) -> Path:
        """Write long.csv, table.csv and table.md into ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.to_long().to_csv(out / "results_long.csv", index=False)
        self.table().to_csv(out / "results_table.csv")
        (out / "results_table.md").write_text(self.to_markdown(), encoding="utf-8")
        return out


class Benchmark:
    """Run a set of models through a set of tasks on one or more datasets."""

    def __init__(
        self,
        models: Sequence[str | CellEmbeddingModel],
        tasks: Sequence[Task],
        n_latent: int = 50,
        random_state: int = 0,
    ):
        if not models:
            raise ValueError("Benchmark needs at least one model")
        if not tasks:
            raise ValueError("Benchmark needs at least one task")
        self.model_specs = list(models)
        self.tasks = list(tasks)
        self.n_latent = n_latent
        self.random_state = random_state

    def _instantiate(self, spec: str | CellEmbeddingModel) -> CellEmbeddingModel:
        if isinstance(spec, CellEmbeddingModel):
            return spec
        # Pass n_latent only to models that accept it (adapters override the arg).
        try:
            return get_model(
                spec, n_latent=self.n_latent, random_state=self.random_state
            )
        except TypeError:
            return get_model(spec)

    def run(
        self, adata: "AnnData", dataset: str = "dataset", verbose: bool = True
    ) -> BenchmarkResult:
        results: list[TaskResult] = []
        errors: list[dict] = []
        timings: dict[str, float] = {}

        for spec in self.model_specs:
            model = self._instantiate(spec)
            name = model.name
            # Embed once; reuse across tasks for fairness and speed.
            try:
                t0 = time.perf_counter()
                model.fit(adata)
                emb = model.embed(adata).embedding
                timings[name] = time.perf_counter() - t0
                cached = _PrecomputedModel(name, emb, model)
            except Exception as exc:  # noqa: BLE001 - report, don't abort sweep
                if verbose:
                    print(f"  [skip] {name}: embedding failed: {exc}")
                errors.append({"model": name, "task": "<embed>", "error": str(exc)})
                continue

            for task in self.tasks:
                try:
                    res = task.run(cached, adata)
                    results.append(res)
                    if verbose:
                        print(
                            f"  {name:>12} | {task.name:<14} "
                            f"{res.primary_metric}={res.score:.4f}"
                        )
                except Exception as exc:  # noqa: BLE001
                    if verbose:
                        print(f"  [skip] {name} / {task.name}: {exc}")
                    errors.append(
                        {"model": name, "task": task.name, "error": str(exc)}
                    )

        return BenchmarkResult(
            results=results, dataset=dataset, errors=errors, timings=timings
        )

    def run_many(
        self, datasets: dict[str, "AnnData"], verbose: bool = True
    ) -> dict[str, BenchmarkResult]:
        """Run the same models/tasks across several named datasets."""
        return {
            name: self.run(adata, dataset=name, verbose=verbose)
            for name, adata in datasets.items()
        }
