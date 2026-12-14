"""Monitoramento de drift e registro de previsões (Requisito 9)."""

from __future__ import annotations

import numpy as np


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6
) -> float:
    """PSI entre a distribuição de referência (treino) e a atual (produção).

    Regra de bolso usada em ``configs/config.yaml``: < 0.1 estável, 0.1 a 0.2 atenção,
    > 0.2 mudança relevante que pede reavaliação do modelo.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        raise ValueError("As duas amostras precisam ter valores não nulos")

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    exp_pct = np.histogram(expected, bins=edges)[0] / expected.size + eps
    act_pct = np.histogram(actual, bins=edges)[0] / actual.size + eps
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def drift_status(psi: float, warning: float = 0.1, alert: float = 0.2) -> str:
    """Classifica o PSI em 'estavel', 'atencao' ou 'alerta'."""
    if psi >= alert:
        return "alerta"
    if psi >= warning:
        return "atencao"
    return "estavel"


def log_predictions(spark, predictions_df, table_name: str) -> None:
    """Anexa previsões (entrada, score, versão do modelo, timestamp) numa tabela Delta.

    TODO: incluir colunas ``model_version``, ``request_id`` e ``scored_at``; não gravar
    identificadores diretos de estudantes.
    """
    raise NotImplementedError
