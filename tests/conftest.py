import pytest

from src.config import load_config


@pytest.fixture
def schema():
    """Esquema de entrada do config (os testes acompanham mudanças no YAML)."""
    return load_config()["input_schema"]


@pytest.fixture
def valid_record():
    """Registro sintético válido para o esquema atual."""
    return {"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}
