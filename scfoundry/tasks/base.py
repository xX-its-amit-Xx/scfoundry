"""Task ABC and the result container the benchmark collects."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

    from ..base import CellEmbeddingModel


@dataclass
class TaskResult:
    """Metrics from running one model through one task.

    ``primary_metric`` names the headline number used for ranking;
    ``higher_is_better`` tells the benchmark which direction wins.
    """

    task_name: str
    model_name: str
    metrics: dict[str, float]
    primary_metric: str
    higher_is_better: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return self.metrics[self.primary_metric]


class Task(abc.ABC):
    """A scoring procedure applied to a model's embedding of an AnnData."""

    name: str = "task"
    #: Name of the metric used for the headline ranking.
    primary_metric: str = "score"
    higher_is_better: bool = True

    @abc.abstractmethod
    def run(self, model: "CellEmbeddingModel", adata: "AnnData") -> TaskResult:
        """Embed ``adata`` with ``model`` and return scored metrics."""
        raise NotImplementedError

    def _result(
        self, model: "CellEmbeddingModel", metrics: dict[str, float], **meta: Any
    ) -> TaskResult:
        return TaskResult(
            task_name=self.name,
            model_name=model.name,
            metrics=metrics,
            primary_metric=self.primary_metric,
            higher_is_better=self.higher_is_better,
            meta=meta,
        )
