"""Leitura da configuração central (configs/config.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carrega o YAML de configuração.

    Args:
        path: caminho do arquivo. Se omitido, usa ``configs/config.yaml``.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def full_table_name(config: dict[str, Any], table_key: str) -> str:
    """Monta o nome completo de uma tabela no Unity Catalog: catalog.schema.table."""
    db = config["databricks"]
    return f"{db['catalog']}.{db['schema']}.{db['tables'][table_key]}"
