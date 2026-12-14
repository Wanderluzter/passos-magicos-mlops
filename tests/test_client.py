import pytest

from src.client import build_payload, invocation_url
from src.predict import InputValidationError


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
