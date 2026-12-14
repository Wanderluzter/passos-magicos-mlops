"""Engenharia de features reproduzível (sem vazamento de informação)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class LeakageError(ValueError):
    """Uma coluna proibida (alvo, identificador ou dado futuro) foi usada como feature."""


def assert_no_leakage(feature_columns: Iterable[str], forbidden: Iterable[str]) -> None:
    """Falha se alguma feature estiver na lista de colunas proibidas."""
    leaked = sorted(set(feature_columns) & set(forbidden))
    if leaked:
        raise LeakageError(f"Colunas proibidas usadas como feature: {leaked}")


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Pré-processamento padrão: imputação + escala (numéricas) e one-hot (categóricas).

    O pré-processador é ajustado só no treino, dentro do Pipeline do modelo, para não
    vazar estatísticas da validação ou do teste.
    """
    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)]
    )


def build_target(df: pd.DataFrame) -> pd.Series:
    """Constrói a variável-alvo.

    TODO (Requisito 1): implementar após definir o alvo com base no dicionário de dados
    (ex.: virada no IPV no ano seguinte ou necessidade de acompanhamento). Não inventar
    rótulos: o alvo precisa ser observável na base.
    """
    raise NotImplementedError("Alvo ainda não definido. Veja docs/model_card.md.")


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Gera a tabela de features (unidade de análise x features + alvo).

    TODO: reorganizar a base em formato aluno-ano, garantir que cada feature esteja
    disponível no momento da previsão e remover identificadores diretos.
    """
    raise NotImplementedError
