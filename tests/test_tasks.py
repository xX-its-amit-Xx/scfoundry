"""Task runners produce sane, in-range metrics with real signal."""

from __future__ import annotations

import numpy as np
import pytest

from scfoundry import get_model
from scfoundry.tasks import (
    BatchIntegration,
    CellTypeClassification,
    PerturbationDirection,
)


def test_classification_beats_chance(pbmc):
    model = get_model("pca", n_latent=10)
    res = CellTypeClassification(label_key="cell_type").run(model, pbmc)
    n_classes = res.metrics["n_classes"]
    assert 0 <= res.metrics["balanced_accuracy"] <= 1
    # Well above 1/n_classes chance on a structured dataset.
    assert res.metrics["balanced_accuracy"] > 1.5 / n_classes
    assert res.primary_metric == "balanced_accuracy"


def test_classification_missing_label_key_raises(pbmc):
    with pytest.raises(KeyError):
        CellTypeClassification(label_key="nope").run(get_model("pca"), pbmc)


def test_integration_metrics_in_range(pancreas):
    model = get_model("pca", n_latent=10)
    res = BatchIntegration(batch_key="batch", label_key="cell_type").run(model, pancreas)
    m = res.metrics
    assert 0 <= m["integration_score"] <= 1
    assert m["iLISI"] >= 1.0  # inverse-Simpson is >= 1 by construction
    assert 0 <= m["cLISI_reward"] <= 1
    assert "ASW_batch" in m and "ASW_celltype" in m


def test_integration_without_labels_uses_mixing_only(pancreas):
    res = BatchIntegration(batch_key="batch", label_key=None).run(
        get_model("pca", n_latent=10), pancreas
    )
    assert "cLISI" not in res.metrics
    assert 0 <= res.metrics["integration_score"] <= 1


def test_perturbation_direction_recovers_signal(pbmc):
    model = get_model("pca", n_latent=10)
    res = PerturbationDirection(condition_key="condition", control_label="control").run(
        model, pbmc
    )
    assert 0 <= res.metrics["direction_auc"] <= 1
    # The bundled data has a real stim program -> recoverable above chance.
    assert res.metrics["direction_auc"] > 0.55
    assert -1 <= res.metrics["direction_consistency"] <= 1


def test_perturbation_requires_both_groups(pbmc):
    with pytest.raises(ValueError):
        PerturbationDirection(
            condition_key="condition", control_label="not-a-real-label"
        ).run(get_model("pca"), pbmc)
