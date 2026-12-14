"""Treino de baseline e candidatos com rastreamento no MLflow (Requisitos 3 e 4)."""

from __future__ import annotations

import subprocess
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.evaluate import classification_metrics


def git_commit_hash() -> str | None:
    """Hash do commit atual, para rastrear a versão do código em cada run."""
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def make_baseline(seed: int = 42) -> BaseEstimator:
    """Baseline simples de referência: prevê a proporção da classe majoritária."""
    return DummyClassifier(strategy="prior", random_state=seed)


def make_candidate(preprocessor, seed: int = 42) -> Pipeline:
    """Modelo candidato.

    TODO (Requisito 3): escolher e justificar o candidato conforme o alvo e o volume
    dos dados (ex.: regressão logística, árvores com gradient boosting).
    """
    raise NotImplementedError("Defina o modelo candidato após a análise exploratória.")


def train_and_log(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    run_name: str,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> tuple[BaseEstimator, dict[str, float], str]:
    """Treina, avalia na validação e registra tudo num run do MLflow.

    Returns:
        (modelo treinado, métricas de validação, run_id)
    """
    import mlflow
    from mlflow.models import infer_signature

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit_hash() or "desconhecido", **(tags or {})})
        mlflow.log_params(params or {})

        model.fit(X_train, y_train)
        y_score = model.predict_proba(X_val)[:, 1]
        metrics = classification_metrics(y_val, y_score)
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_val, y_score)
        mlflow.sklearn.log_model(
            model, artifact_path="model", signature=signature, input_example=X_val.head(3)
        )
        # TODO: registrar artefatos extras (matriz de confusão, curva PR, análise de erros).
        return model, metrics, run.info.run_id
