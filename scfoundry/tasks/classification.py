"""Cell-type classification: can a simple head read identity off the embedding?

This is the most direct test of whether an embedding captured biology. We train a
classifier head (logistic regression or a small MLP) on a *held-out* split of the
embedded cells and report balanced accuracy and macro-F1 on the test cells. The
split is stratified and seeded so every model is judged on the same partition.

The point of using a deliberately weak head is fairness: we are scoring the
*embedding*, not the head. A great embedding makes even logistic regression sing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .base import Task, TaskResult

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

    from ..base import CellEmbeddingModel


class CellTypeClassification(Task):
    """Train a head on embeddings and score held-out cell-type prediction."""

    name = "classification"
    primary_metric = "balanced_accuracy"
    higher_is_better = True

    def __init__(
        self,
        label_key: str = "cell_type",
        head: Literal["logreg", "mlp"] = "logreg",
        test_size: float = 0.25,
        random_state: int = 0,
        max_iter: int = 1000,
        # Knobs a foundation-model adapter may read during .finetune():
        finetune_epochs: int = 1,
        lr: float = 5e-5,
    ):
        self.label_key = label_key
        self.head = head
        self.test_size = test_size
        self.random_state = random_state
        self.max_iter = max_iter
        self.finetune_epochs = finetune_epochs
        self.lr = lr

    def _make_head(self):
        if self.head == "logreg":
            return LogisticRegression(
                max_iter=self.max_iter,
                class_weight="balanced",
                random_state=self.random_state,
            )
        return MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=self.max_iter,
            early_stopping=True,
            random_state=self.random_state,
        )

    def run(self, model: "CellEmbeddingModel", adata: "AnnData") -> TaskResult:
        if self.label_key not in adata.obs:
            raise KeyError(
                f"classification needs adata.obs[{self.label_key!r}]; present: "
                f"{list(adata.obs.columns)}"
            )
        y = adata.obs[self.label_key].astype(str).to_numpy()
        emb = model.embed(adata).embedding

        # Drop classes too rare to stratify a train/test split.
        classes, counts = np.unique(y, return_counts=True)
        keep_classes = set(classes[counts >= 2])
        mask = np.array([c in keep_classes for c in y])
        emb, y = emb[mask], y[mask]

        Xtr, Xte, ytr, yte = train_test_split(
            emb,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        scaler = StandardScaler().fit(Xtr)
        head = self._make_head().fit(scaler.transform(Xtr), ytr)
        pred = head.predict(scaler.transform(Xte))

        metrics = {
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
            "accuracy": float(accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "n_classes": float(len(keep_classes)),
            "n_test": float(len(yte)),
        }
        return self._result(model, metrics, head=self.head, label_key=self.label_key)
