"""Cliente que consome o modelo implantado no Model Serving (Requisito 8).

Duas formas de chamar o mesmo endpoint REST:

1. Dentro do Databricks (notebook), sem lidar com token:
       from src.client import score_with_mlflow
       score_with_mlflow(registros)

2. De fora do workspace (script, app), via HTTP:
       export DATABRICKS_HOST=https://<seu-workspace>.cloud.databricks.com
       export DATABRICKS_TOKEN=<token pessoal>   # nunca commitar
       python -m src.client

A URL segue o formato https://<host>/serving-endpoints/<endpoint>/invocations.
Host e token vêm só de variáveis de ambiente (ou Databricks Secrets); nunca ficam no código.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from src.config import load_config
from src.predict import DISCLAIMER, validate_input


def endpoint_name(config: dict[str, Any] | None = None) -> str:
    """Nome do endpoint: variável SERVING_ENDPOINT_NAME ou ``serving.endpoint_name`` do config."""
    config = config or load_config()
    return os.environ.get("SERVING_ENDPOINT_NAME") or config["serving"]["endpoint_name"]


def invocation_url(host: str | None = None, name: str | None = None) -> str:
    """URL REST de inferência do endpoint.

    Usa SERVING_ENDPOINT_URL se definida; senão monta a partir de DATABRICKS_HOST.
    """
    explicit = os.environ.get("SERVING_ENDPOINT_URL")
    if explicit and not (host or name):
        return explicit
    host = host or os.environ.get("DATABRICKS_HOST")
    if not host:
        raise OSError("Defina DATABRICKS_HOST ou SERVING_ENDPOINT_URL")
    return f"{host.rstrip('/')}/serving-endpoints/{name or endpoint_name()}/invocations"


def build_payload(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Valida os registros e monta o corpo no formato ``dataframe_records``."""
    schema = load_config()["input_schema"]
    X = validate_input(list(records), schema)
    return {"dataframe_records": X.to_dict(orient="records")}


def score_with_mlflow(records: list[Mapping[str, Any]], name: str | None = None) -> dict[str, Any]:
    """Chama o endpoint com ``mlflow.deployments`` (autenticação do próprio workspace)."""
    from mlflow.deployments import get_deploy_client

    client = get_deploy_client("databricks")
    return client.predict(endpoint=name or endpoint_name(), inputs=build_payload(records))


def score_endpoint(
    records: list[Mapping[str, Any]],
    url: str | None = None,
    token: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Chama o endpoint via HTTP com token pessoal lido de DATABRICKS_TOKEN."""
    import requests

    token = token or os.environ.get("DATABRICKS_TOKEN")
    if not token:
        raise OSError("Defina DATABRICKS_TOKEN (variável de ambiente ou Secrets)")

    response = requests.post(
        url or invocation_url(),
        headers={"Authorization": f"Bearer {token}"},
        json=build_payload(records),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    # Exemplo sintético (não corresponde a nenhum estudante real).
    example = [{"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}]
    print(json.dumps(score_endpoint(example), indent=2, ensure_ascii=False))
    print(DISCLAIMER)
