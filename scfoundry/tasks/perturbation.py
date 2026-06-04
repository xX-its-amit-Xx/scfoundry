"""Perturbation-direction readout: is a treatment effect linearly readable?

Many single-cell experiments contrast a control population against a perturbed one
(a drug, a knockout, a stimulus). A useful embedding should place the perturbation
along a consistent, recoverable *direction*. We test that directly:

  1. Split cells into two halves.
  2. On half A, estimate the perturbation direction d = mean(perturbed) - mean(control).
  3. On held-out half B, project cells onto d and measure how well the projection
     separates perturbed from control (ROC-AUC). Held-out so we can't cheat.
  4. Re-estimate d on half B and report cos(d_A, d_B): is the direction stable?

High AUC + high cosine == the effect is a clean, reproducible linear axis in the
embedding. This is a lightweight stand-in for the directional logic used in
perturbation-response models, runnable on any control/perturbed AnnData.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import roc_auc_score

from .base import Task, TaskResult

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData

    from ..base import CellEmbeddingModel


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class PerturbationDirection(Task):
    """Score whether perturbation vs control is a recoverable linear direction."""

    name = "perturbation"
    primary_metric = "direction_auc"
    higher_is_better = True

    def __init__(
        self,
        condition_key: str = "condition",
        control_label: str = "control",
        random_state: int = 0,
    ):
        self.condition_key = condition_key
        self.control_label = control_label
        self.random_state = random_state

    def _direction(self, emb, is_pert) -> np.ndarray:
        return emb[is_pert].mean(0) - emb[~is_pert].mean(0)

    def run(self, model: "CellEmbeddingModel", adata: "AnnData") -> TaskResult:
        if self.condition_key not in adata.obs:
            raise KeyError(f"perturbation needs adata.obs[{self.condition_key!r}]")
        cond = adata.obs[self.condition_key].astype(str).to_numpy()
        is_pert = cond != self.control_label
        if is_pert.all() or (~is_pert).all():
            raise ValueError(
                f"need both control (=={self.control_label!r}) and perturbed cells; "
                f"got control={int((~is_pert).sum())}, perturbed={int(is_pert.sum())}"
            )

        emb = model.embed(adata).embedding
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(emb.shape[0])
        half = order[: len(order) // 2]
        rest = order[len(order) // 2 :]

        d_a = self._direction(emb[half], is_pert[half])
        d_b = self._direction(emb[rest], is_pert[rest])

        # Held-out separation: project half B onto direction learned on half A.
        proj_b = emb[rest] @ _unit(d_a)
        auc = self._safe_auc(is_pert[rest], proj_b)
        # And the symmetric direction (A scored by B) for a stable average.
        proj_a = emb[half] @ _unit(d_b)
        auc2 = self._safe_auc(is_pert[half], proj_a)
        mean_auc = float(np.nanmean([auc, auc2]))

        cos = float(np.dot(_unit(d_a), _unit(d_b)))
        # Effect size: distance between class means relative to within spread.
        full_d = self._direction(emb, is_pert)
        spread = emb.std(0).mean() + 1e-8
        effect = float(np.linalg.norm(full_d) / spread)

        metrics = {
            "direction_auc": mean_auc,
            "direction_consistency": cos,  # cosine of the two half-estimates
            "effect_size": effect,
        }
        return self._result(model, metrics, condition_key=self.condition_key)

    def _safe_auc(self, y_true, score) -> float:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        auc = roc_auc_score(y_true, score)
        # The sign of the direction is arbitrary; report the informative side.
        return float(max(auc, 1 - auc))
