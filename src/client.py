"""Cliente que consome o modelo implantado no Model Serving (Requisito 8).

Duas formas de chamar o mesmo endpoint REST:

1. Dentro do Databricks (notebook 03), sem lidar com token:
       from src.client import score_with_mlflow
       score_with_mlflow([{"inde": 7.3, "fase": 2}])

2. De fora do workspace (script, app), via HTTP:
       export DATABRICKS_HOST=https://<seu-workspace>.cloud.databricks.com
       export DATABRICKS_TOKEN=<token pessoal>   # nunca commitar
       python -m src.client --inde 7.3 --fase 2

A URL segue o formato https://<host>/serving-endpoints/<endpoint>/invocations.
Host e token vêm só de variáveis de ambiente (ou Databricks Secrets); nunca ficam no código.

A entrada é validada aqui antes de sair (erro claro e nenhuma chamada desnecessária) e de
novo dentro do modelo servido (quem chamar o endpoint direto também recebe HTTP 400 com a
lista de erros).
"""

from __future__ import annotations

import argparse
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


def build_payload(records: list[Mapping[str, Any]], validate: bool = True) -> dict[str, Any]:
    """Monta o corpo no formato ``dataframe_records``.

    Com ``validate=True`` (padrão), valida contra o ``input_schema`` e falha com
    ``InputValidationError`` antes de chamar o endpoint. ``validate=False`` existe só para
    demonstrar a validação do lado do servidor.
    """
    if not validate:
        return {"dataframe_records": [dict(r) for r in records]}
    schema = load_config()["input_schema"]
    X = validate_input(list(records), schema)
    return {"dataframe_records": X.to_dict(orient="records")}


def predictions_from_response(response: Any) -> list[dict[str, Any]]:
    """Lista de previsões (um dict por registro) a partir da resposta do endpoint."""
    if isinstance(response, Mapping) or hasattr(response, "get"):
        preds = response.get("predictions", response)
    else:
        preds = response
    if isinstance(preds, Mapping):  # formato "colunas -> listas"
        keys = list(preds)
        n = len(preds[keys[0]]) if keys else 0
        return [{k: preds[k][i] for k in keys} for i in range(n)]
    return [dict(p) for p in preds]


def explain(prediction: Mapping[str, Any]) -> str:
    """Texto curto para mostrar a quem vai usar o sinal (nunca como decisão)."""
    sinal = "ACENDE" if prediction.get("sinal_de_atencao") else "não acende"
    return (
        f"Sinal de atenção {sinal}: probabilidade de queda de Pedra "
        f"{float(prediction['probabilidade_queda']):.0%} (limite {prediction['threshold']}). "
        f"{prediction.get('leitura', '')}\n{prediction.get('aviso', DISCLAIMER)}"
    )


def score_with_mlflow(
    records: list[Mapping[str, Any]], name: str | None = None, validate: bool = True
) -> dict[str, Any]:
    """Chama o endpoint com ``mlflow.deployments`` (autenticação do próprio workspace)."""
    from mlflow.deployments import get_deploy_client

    client = get_deploy_client("databricks")
    payload = build_payload(records, validate=validate)
    return client.predict(endpoint=name or endpoint_name(), inputs=payload)


def score_endpoint(
    records: list[Mapping[str, Any]],
    url: str | None = None,
    token: str | None = None,
    timeout: int = 30,
    validate: bool = True,
) -> dict[str, Any]:
    """Chama o endpoint via HTTP com token pessoal lido de DATABRICKS_TOKEN.

    Raises:
        InputValidationError: entrada inválida (antes da chamada).
        requests.HTTPError: o endpoint recusou (ex.: 400 com a lista de erros).
    """
    import requests

    token = token or os.environ.get("DATABRICKS_TOKEN")
    if not token:
        raise OSError("Defina DATABRICKS_TOKEN (variável de ambiente ou Secrets)")

    response = requests.post(
        url or invocation_url(),
        headers={"Authorization": f"Bearer {token}"},
        json=build_payload(records, validate=validate),
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise requests.HTTPError(
            f"{response.status_code} do endpoint: {response.text}", response=response
        )
    return response.json()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Consulta o endpoint do modelo Passos Mágicos")
    parser.add_argument("--inde", type=float, default=7.3, help="INDE do aluno no ano t")
    parser.add_argument("--fase", type=int, default=2, help="fase do aluno no ano t")
    args = parser.parse_args(argv)
    # Exemplo sintético por padrão (não corresponde a nenhum estudante real).
    response = score_endpoint([{"inde": args.inde, "fase": args.fase}])
    for pred in predictions_from_response(response):
        print(json.dumps(pred, indent=2, ensure_ascii=False))
        print(explain(pred))


if __name__ == "__main__":
    main()
