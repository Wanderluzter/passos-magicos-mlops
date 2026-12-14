"""Monitoramento de drift e registro de previsões (Requisito 9).

- ``predictions_log``: uma linha por registro enviado ao endpoint (aceito ou recusado), com
  entrada, saída, versão do modelo e horário. Sem identificador de aluno.
- ``log_predictions``: grava esse log na tabela Delta ``pede_predictions``.
- ``drift_report``: PSI de cada coluna entre a referência (treino 2022->24) e o período atual.
- ``operational_summary``: volume, taxa de recusa e taxa de alerta do log.

Limites e o que fazer em cada caso estão em ``docs/monitoring_plan.md``.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

LOG_COLUMNS = [
    "request_id",
    "scored_at",
    "endpoint",
    "model_name",
    "model_version",
    "status",
    "erro",
    "inde",
    "fase",
    "pedra_atual",
    "dist_corte_inferior",
    "probabilidade_queda",
    "sinal_de_atencao",
    "threshold",
]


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


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: Sequence[str],
    warning: float = 0.1,
    alert: float = 0.2,
    min_rows: int = 30,
) -> pd.DataFrame:
    """PSI por coluna entre ``reference`` e ``current``.

    Com menos de ``min_rows`` valores no período atual o PSI não é confiável: a linha sai com
    status ``amostra_pequena`` e PSI nulo.
    """
    rows = []
    for col in columns:
        ref = pd.to_numeric(reference[col], errors="coerce").to_numpy(dtype=float)
        cur = pd.to_numeric(current[col], errors="coerce").to_numpy(dtype=float)
        n_ref, n_cur = int(np.isfinite(ref).sum()), int(np.isfinite(cur).sum())
        if n_cur < min_rows or n_ref == 0:
            psi, status = float("nan"), "amostra_pequena"
        else:
            psi = population_stability_index(ref, cur)
            status = drift_status(psi, warning, alert)
        rows.append(
            {
                "coluna": col,
                "psi": psi,
                "status": status,
                "n_referencia": n_ref,
                "n_atual": n_cur,
                "media_referencia": float(np.nanmean(ref)) if n_ref else float("nan"),
                "media_atual": float(np.nanmean(cur)) if n_cur else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def predictions_log(
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]] | None,
    endpoint: str,
    model_name: str,
    model_version: str | int,
    error: str | None = None,
    request_id: str | None = None,
    scored_at: datetime | None = None,
) -> pd.DataFrame:
    """Uma linha por registro de uma chamada ao endpoint.

    Se a chamada foi recusada, passe ``predictions=None`` e ``error``: as linhas saem com
    ``status='recusado'`` e sem previsão, para medir a taxa de erro.
    Só as colunas de ``LOG_COLUMNS`` são gravadas, então nada além do esquema de entrada
    (inde, fase) chega ao log, mesmo que o registro traga outros campos.
    """
    request_id = request_id or str(uuid.uuid4())
    scored_at = scored_at or _utc_now()
    if predictions is not None and len(predictions) != len(records):
        raise ValueError("Número de previsões diferente do número de registros")

    rows = []
    for i, rec in enumerate(records):
        pred = predictions[i] if predictions is not None else {}
        row = {
            "request_id": request_id,
            "scored_at": scored_at,
            "endpoint": endpoint,
            "model_name": model_name,
            "model_version": str(model_version),
            "status": "ok" if predictions is not None else "recusado",
            "erro": None if predictions is not None else (error or "erro desconhecido")[:1000],
            "inde": rec.get("inde"),
            "fase": rec.get("fase"),
        }
        for col in LOG_COLUMNS[9:]:
            row[col] = pred.get(col)
        rows.append(row)
    df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    for col in ("inde", "dist_corte_inferior", "probabilidade_queda", "threshold"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["fase"] = pd.to_numeric(df["fase"], errors="coerce").astype("float64")
    df["sinal_de_atencao"] = df["sinal_de_atencao"].astype("boolean")
    df["pedra_atual"] = df["pedra_atual"].astype("string")
    df["erro"] = df["erro"].astype("string")
    return df


def operational_summary(log: pd.DataFrame) -> dict[str, float]:
    """Métricas operacionais do log: volume, recusas e alertas."""
    n = len(log)
    ok = log[log["status"] == "ok"]
    return {
        "registros": float(n),
        "chamadas": float(log["request_id"].nunique()) if n else 0.0,
        "taxa_recusa": float((log["status"] != "ok").mean()) if n else float("nan"),
        "taxa_alerta": float(ok["sinal_de_atencao"].astype(float).mean()) if len(ok) else
        float("nan"),
        "probabilidade_media": float(ok["probabilidade_queda"].mean()) if len(ok) else
        float("nan"),
    }


def log_predictions(spark, predictions_df: pd.DataFrame, table_name: str) -> None:
    """Anexa o log (``predictions_log``) numa tabela Delta do Unity Catalog."""
    missing = [c for c in LOG_COLUMNS if c not in predictions_df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no log de previsões: {missing}")
    df = predictions_df[LOG_COLUMNS].copy()
    # tipos simples para o Spark (sem dtypes "nullable" do pandas)
    df["sinal_de_atencao"] = df["sinal_de_atencao"].astype(object).where(
        df["sinal_de_atencao"].notna(), None
    )
    for col in ("pedra_atual", "erro"):
        df[col] = df[col].astype(object).where(df[col].notna(), None)
    schema = (
        "request_id string, scored_at timestamp, endpoint string, model_name string, "
        "model_version string, status string, erro string, inde double, fase double, "
        "pedra_atual string, dist_corte_inferior double, probabilidade_queda double, "
        "sinal_de_atencao boolean, threshold double"
    )
    (
        spark.createDataFrame(df, schema=schema)
        .write.mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(table_name)
    )
