"""Métricas de avaliação e quality gate (Requisitos 3 e 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Métricas de classificação binária a partir das probabilidades da classe positiva.

    O threshold padrão de 0.5 é só um ponto de partida: a escolha final precisa ser
    justificada pelo custo de falsos positivos e falsos negativos.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
    return metrics


@dataclass
class GateResult:
    """Decisão do quality gate com a justificativa de cada critério."""

    approved: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def quality_gate(
    candidate: dict[str, float],
    baseline: dict[str, float],
    primary_metric: str,
    min_primary_metric: float,
    min_improvement_over_baseline: float = 0.0,
    secondary_constraints: dict[str, float] | None = None,
) -> GateResult:
    """Aplica os critérios definidos previamente em ``configs/config.yaml``.

    O candidato só é aprovado se:
      1. a métrica principal atingir o mínimo absoluto;
      2. superar o baseline pelo ganho mínimo exigido;
      3. cumprir cada restrição secundária (mínimos por métrica).
    """
    if primary_metric not in candidate or primary_metric not in baseline:
        raise KeyError(f"Métrica principal '{primary_metric}' ausente nos resultados")

    cand = candidate[primary_metric]
    base = baseline[primary_metric]
    checks = {
        "min_primary_metric": cand >= min_primary_metric,
        "beats_baseline": (cand - base) >= min_improvement_over_baseline,
    }
    for metric, minimum in (secondary_constraints or {}).items():
        checks[f"min_{metric}"] = candidate.get(metric, float("-inf")) >= minimum

    return GateResult(
        approved=all(checks.values()),
        checks=checks,
        details={
            "primary_metric": primary_metric,
            "candidate": cand,
            "baseline": base,
            "improvement": cand - base,
        },
    )
