.PHONY: help install install-dev lint format test coverage clean

PYTHON ?= python3

help:  ## Lista os comandos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Instala as dependências de execução
	$(PYTHON) -m pip install -r requirements.txt

install-dev:  ## Instala dependências de desenvolvimento e o pacote em modo editável
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

lint:  ## Verifica estilo com ruff
	$(PYTHON) -m ruff check src tests

format:  ## Formata o código com ruff
	$(PYTHON) -m ruff format src tests

test:  ## Roda os testes
	$(PYTHON) -m pytest

coverage:  ## Roda os testes com cobertura
	$(PYTHON) -m pytest --cov=src --cov-report=term-missing

clean:  ## Remove caches e artefatos locais
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info mlruns
