import math

import numpy as np
import pytest

from src.predict import DISCLAIMER, InputValidationError, predict, validate_input


def test_valid_record_returns_dataframe(schema, valid_record):
    df = validate_input(valid_record, schema)
    assert list(df.columns) == list(schema)
    assert len(df) == 1
    assert df["fase"].dtype == "int64"


def test_valid_batch(schema, valid_record):
    df = validate_input([valid_record, {**valid_record, "fase": 3}], schema)
    assert len(df) == 2


def test_missing_field(schema, valid_record):
    record = {k: v for k, v in valid_record.items() if k != "IDA"}
    with pytest.raises(InputValidationError, match="campos ausentes"):
        validate_input(record, schema)


def test_unexpected_field(schema, valid_record):
    with pytest.raises(InputValidationError, match="não esperados"):
        validate_input({**valid_record, "nome_aluno": "x"}, schema)


@pytest.mark.parametrize("bad_value", ["7", True, [1]])
def test_wrong_type(schema, valid_record, bad_value):
    with pytest.raises(InputValidationError, match="deve ser float"):
        validate_input({**valid_record, "IEG": bad_value}, schema)


@pytest.mark.parametrize("value", [None, math.nan])
def test_null_not_allowed(schema, valid_record, value):
    with pytest.raises(InputValidationError, match="não pode ser nulo"):
        validate_input({**valid_record, "IAA": value}, schema)


@pytest.mark.parametrize("value", [-0.1, 10.5])
def test_out_of_range(schema, valid_record, value):
    with pytest.raises(InputValidationError, match="(abaixo do mínimo|acima do máximo)"):
        validate_input({**valid_record, "IPS": value}, schema)


def test_non_integer_phase(schema, valid_record):
    with pytest.raises(InputValidationError, match="deve ser int"):
        validate_input({**valid_record, "fase": 2.5}, schema)


def test_empty_input(schema):
    with pytest.raises(InputValidationError):
        validate_input([], schema)


def test_all_errors_reported_with_index(schema, valid_record):
    bad = {**valid_record, "IAN": 11, "IDA": None}
    with pytest.raises(InputValidationError) as exc:
        validate_input([valid_record, bad], schema)
    assert len(exc.value.errors) == 2
    assert all(e.startswith("registro 1") for e in exc.value.errors)


class _FakeModel:
    def predict_proba(self, X):
        p = np.full(len(X), 0.7)
        return np.column_stack([1 - p, p])


def test_predict_returns_interpretable_output(schema, valid_record):
    out = predict(_FakeModel(), valid_record, schema, threshold=0.6)
    assert out == [
        {"score": 0.7, "sinal_de_atencao": True, "threshold": 0.6, "aviso": DISCLAIMER}
    ]


def test_predict_rejects_invalid_input_before_model(schema, valid_record):
    class ExplodingModel:
        def predict_proba(self, X):
            raise AssertionError("o modelo não deveria ser chamado")

    with pytest.raises(InputValidationError):
        predict(ExplodingModel(), {**valid_record, "IPP": 99}, schema)
