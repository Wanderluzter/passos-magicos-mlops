"""Validação de entrada e inferência (Requisitos 7 e 8).

A validação roda antes de qualquer chamada ao modelo, tanto no cliente quanto no
modelo implantado, para que entradas inválidas gerem um erro claro em vez de uma
previsão silenciosamente errada.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Sinal de apoio à investigação pedagógica. Não é um rótulo definitivo sobre o "
    "estudante e não substitui a avaliação da equipe."
)

def _is_bool(v: Any) -> bool:
    return isinstance(v, (bool, np.bool_))


# numbers.Real/Integral também aceitam os tipos do numpy (o Model Serving entrega DataFrames)
_TYPE_CHECKS = {
    "float": lambda v: isinstance(v, numbers.Real) and not _is_bool(v),
    "int": lambda v: (isinstance(v, numbers.Integral) and not _is_bool(v))
    or (isinstance(v, numbers.Real) and not _is_bool(v) and float(v).is_integer()),
    "str": lambda v: isinstance(v, str),
}


class InputValidationError(ValueError):
    """Entrada inválida para o modelo. ``errors`` lista cada problema encontrado."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Entrada inválida: " + "; ".join(errors))


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, numbers.Real) and not _is_bool(value) and math.isnan(value)


def validate_record(
    record: Mapping[str, Any], schema: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Valida um registro contra o esquema e devolve a lista de erros (vazia se ok)."""
    errors: list[str] = []
    if not isinstance(record, Mapping):
        return [f"registro deve ser um objeto chave-valor, recebido {type(record).__name__}"]

    missing = [col for col in schema if col not in record]
    if missing:
        errors.append(f"campos ausentes: {missing}")
    extra = [col for col in record if col not in schema]
    if extra:
        errors.append(f"campos não esperados: {extra}")

    for col, spec in schema.items():
        if col not in record:
            continue
        value = record[col]
        if _is_missing(value):
            if not spec.get("nullable", False):
                errors.append(f"'{col}' não pode ser nulo")
            continue
        expected = spec.get("type", "float")
        check = _TYPE_CHECKS.get(expected)
        if check is None:
            raise ValueError(f"Tipo '{expected}' não suportado no esquema de '{col}'")
        if not check(value):
            errors.append(f"'{col}' deve ser {expected}, recebido {type(value).__name__}")
            continue
        if expected in {"float", "int"}:
            if not math.isfinite(float(value)):
                errors.append(f"'{col}' deve ser um número finito")
                continue
            if "min" in spec and value < spec["min"]:
                errors.append(f"'{col}'={value} abaixo do mínimo {spec['min']}")
            if "max" in spec and value > spec["max"]:
                errors.append(f"'{col}'={value} acima do máximo {spec['max']}")
    return errors


def validate_input(
    records: list[Mapping[str, Any]] | Mapping[str, Any],
    schema: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Valida um ou mais registros e devolve um DataFrame pronto para o modelo.

    Raises:
        InputValidationError: se houver qualquer problema, com todos os erros listados
            e o índice do registro correspondente.
    """
    if isinstance(records, Mapping):
        records = [records]
    if not isinstance(records, list) or not records:
        raise InputValidationError(["a entrada deve ter pelo menos um registro"])

    errors: list[str] = []
    for i, record in enumerate(records):
        errors.extend(f"registro {i}: {e}" for e in validate_record(record, schema))
    if errors:
        raise InputValidationError(errors)

    df = pd.DataFrame(records, columns=list(schema))
    for col, spec in schema.items():
        if spec.get("type") == "int":
            df[col] = df[col].astype("int64")
        elif spec.get("type") == "float":
            df[col] = df[col].astype("float64")
    return df


def predict(
    model: Any,
    records: list[Mapping[str, Any]] | Mapping[str, Any],
    schema: Mapping[str, Mapping[str, Any]],
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Valida a entrada, chama o modelo e devolve uma saída interpretável.

    ``model`` pode ser um estimador scikit-learn (com ``predict_proba``) ou um modelo
    pyfunc do MLflow (com ``predict``, devolvendo a probabilidade da classe positiva).
    """
    X = validate_input(records, schema)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    else:
        scores = pd.Series(model.predict(X)).to_numpy(dtype=float).ravel()

    return [
        {
            "score": round(float(s), 4),
            "sinal_de_atencao": bool(s >= threshold),
            "threshold": threshold,
            "aviso": DISCLAIMER,
        }
        for s in scores
    ]
