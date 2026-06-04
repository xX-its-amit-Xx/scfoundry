"""Downstream tasks that score an embedding's usefulness.

Each task takes a model + AnnData, produces metrics, and reports whether *higher
is better* so the benchmark can rank fairly:

    CellTypeClassification  -- can a head read cell identity off the embedding?
    BatchIntegration        -- are batches mixed while biology is preserved?
    PerturbationDirection   -- is a treatment effect linearly readable?
"""

from __future__ import annotations

from .base import Task, TaskResult
from .classification import CellTypeClassification
from .integration import BatchIntegration
from .perturbation import PerturbationDirection

__all__ = [
    "Task",
    "TaskResult",
    "CellTypeClassification",
    "BatchIntegration",
    "PerturbationDirection",
]
