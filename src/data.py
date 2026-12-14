"""Ingestão e verificações de qualidade dos dados (Requisito 2).

As funções de qualidade usam pandas para poderem ser testadas fora do Databricks.
No Databricks, converta um Spark DataFrame com ``.toPandas()`` em amostras ou
reimplemente as checagens com PySpark se o volume exigir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class QualityReport:
    """Resultado consolidado das verificações de qualidade."""

    n_rows: int
    n_cols: int
    dtypes: dict[str, str]
    null_counts: dict[str, int]
    duplicate_rows: int
    duplicate_keys: int
    out_of_range: dict[str, int] = field(default_factory=dict)
    target_distribution: dict[Any, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Critério mínimo: sem duplicatas e sem valores fora da faixa plausível."""
        return self.duplicate_rows == 0 and self.duplicate_keys == 0 and not any(
            self.out_of_range.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "passed": self.passed}


def load_raw(path: str | Path, sheet_name: str | int | None = 0) -> pd.DataFrame:
    """Lê a base original (CSV ou Excel) para uso local.

    No Databricks, prefira ler o arquivo do Volume com Spark e gravar em Delta
    (veja ``notebooks/01_data_quality_and_features.py``).
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Formato não suportado: {path.suffix}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza nomes de colunas: sem espaços nas pontas e espaços internos como '_'.

    TODO: alinhar com os nomes do dicionário de dados (a base pode ter colunas por ano,
    como ``INDE_2022``, que precisam ser reorganizadas em formato longo aluno-ano).
    """
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    return out


def check_nulls(df: pd.DataFrame) -> dict[str, int]:
    """Conta nulos por coluna."""
    return {col: int(n) for col, n in df.isna().sum().items()}


def check_duplicates(df: pd.DataFrame, key_columns: list[str] | None = None) -> tuple[int, int]:
    """Retorna (linhas totalmente duplicadas, chaves duplicadas).

    Args:
        key_columns: colunas que deveriam identificar uma linha de forma única
            (ex.: aluno + ano). Se vazio, a segunda contagem é 0.
    """
    full = int(df.duplicated().sum())
    keys = int(df.duplicated(subset=key_columns).sum()) if key_columns else 0
    return full, keys


def check_ranges(df: pd.DataFrame, ranges: dict[str, tuple[float, float]]) -> dict[str, int]:
    """Conta valores fora da faixa plausível [min, max] em cada coluna informada.

    Nulos não contam como fora da faixa (são tratados em ``check_nulls``).
    """
    result: dict[str, int] = {}
    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        result[col] = int(((values < lo) | (values > hi)).sum())
    return result


def target_distribution(df: pd.DataFrame, target: str | None) -> dict[Any, int]:
    """Distribuição do alvo (contagem por classe). Vazio se o alvo ainda não foi definido."""
    if not target or target not in df.columns:
        return {}
    return {k: int(v) for k, v in df[target].value_counts(dropna=False).items()}


def run_quality_checks(
    df: pd.DataFrame,
    ranges: dict[str, tuple[float, float]] | None = None,
    key_columns: list[str] | None = None,
    target: str | None = None,
) -> QualityReport:
    """Executa todas as verificações e devolve um ``QualityReport``."""
    full_dups, key_dups = check_duplicates(df, key_columns)
    return QualityReport(
        n_rows=len(df),
        n_cols=df.shape[1],
        dtypes={c: str(t) for c, t in df.dtypes.items()},
        null_counts=check_nulls(df),
        duplicate_rows=full_dups,
        duplicate_keys=key_dups,
        out_of_range=check_ranges(df, ranges or {}),
        target_distribution=target_distribution(df, target),
    )


def ranges_from_schema(input_schema: dict[str, dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Extrai as faixas plausíveis do ``input_schema`` do config."""
    return {
        col: (spec["min"], spec["max"])
        for col, spec in input_schema.items()
        if "min" in spec and "max" in spec
    }
