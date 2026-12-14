"""Cliente simples que consome o modelo implantado (Requisito 8).

Uso:
    export DATABRICKS_HOST=...  DATABRICKS_TOKEN=...  SERVING_ENDPOINT_NAME=...
    python -m src.client

As credenciais vêm só de variáveis de ambiente (ou Secrets no Databricks). Nunca as
escreva no código ou nos notebooks.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from src.config import load_config
from src.predict import DISCLAIMER, validate_input


def score_endpoint(
    records: list[Mapping[str, Any]],
    endpoint_name: str | None = None,
    host: str | None = None,
    token: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Valida os registros localmente e chama o endpoint REST de Model Serving."""
    import requests

    host = host or os.environ["DATABRICKS_HOST"]
    token = token or os.environ["DATABRICKS_TOKEN"]
    endpoint_name = endpoint_name or os.environ["SERVING_ENDPOINT_NAME"]

    schema = load_config()["input_schema"]
    X = validate_input(list(records), schema)

    response = requests.post(
        f"{host.rstrip('/')}/serving-endpoints/{endpoint_name}/invocations",
        headers={"Authorization": f"Bearer {token}"},
        json={"dataframe_records": X.to_dict(orient="records")},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    # Exemplo sintético (não corresponde a nenhum estudante real).
    example = [{"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}]
    print(json.dumps(score_endpoint(example), indent=2, ensure_ascii=False))
    print(DISCLAIMER)
