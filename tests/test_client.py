import pytest

from src.client import build_payload, explain, invocation_url, predictions_from_response
from src.predict import DISCLAIMER, InputValidationError


def test_invocation_url_from_host(monkeypatch):
    monkeypatch.delenv("SERVING_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("DATABRICKS_HOST", "https://exemplo.cloud.databricks.com/")
    monkeypatch.setenv("SERVING_ENDPOINT_NAME", "meu_endpoint")
    assert (
        invocation_url()
        == "https://exemplo.cloud.databricks.com/serving-endpoints/meu_endpoint/invocations"
    )


def test_invocation_url_explicit(monkeypatch):
    monkeypatch.setenv("SERVING_ENDPOINT_URL", "https://x/serving-endpoints/e/invocations")
    assert invocation_url() == "https://x/serving-endpoints/e/invocations"


def test_invocation_url_requires_host(monkeypatch):
    monkeypatch.delenv("SERVING_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    with pytest.raises(OSError):
        invocation_url()


def test_payload_format(valid_record):
    payload = build_payload([valid_record])
    assert payload == {"dataframe_records": [valid_record]}


def test_payload_rejects_invalid(valid_record):
    with pytest.raises(InputValidationError):
        build_payload([{**valid_record, "IDA": 50}])


def test_payload_rejects_scope_fields(valid_record):
    with pytest.raises(InputValidationError, match="não esperados"):
        build_payload([{**valid_record, "nome": "Aluno X"}])


def test_payload_without_validation_is_sent_as_is():
    payload = build_payload([{"inde": "x", "fase": 99}], validate=False)
    assert payload == {"dataframe_records": [{"inde": "x", "fase": 99}]}


def test_predictions_from_response_formats():
    rec = {"probabilidade_queda": 0.4, "sinal_de_atencao": True}
    assert predictions_from_response({"predictions": [rec]}) == [rec]
    assert predictions_from_response(
        {"predictions": {"probabilidade_queda": [0.4], "sinal_de_atencao": [True]}}
    ) == [rec]
    assert predictions_from_response([rec]) == [rec]


def test_explain_never_reads_as_decision():
    text = explain(
        {
            "probabilidade_queda": 0.42,
            "sinal_de_atencao": True,
            "threshold": 0.3,
            "leitura": "Ágata, 0.10 ponto(s) acima do corte de baixo da faixa.",
        }
    )
    assert "ACENDE" in text and "42%" in text
    assert DISCLAIMER in text
