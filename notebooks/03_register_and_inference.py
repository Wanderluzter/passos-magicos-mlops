# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Registro, deploy e inferência
# MAGIC
# MAGIC **Objetivo:** registrar a versão aprovada no Unity Catalog com assinatura, implantar em
# MAGIC um endpoint REST de **Model Serving** e demonstrar inferência válida e inválida.
# MAGIC Cobre os Requisitos 5, 7, 8 e 9 e os Entregáveis 04, 06 e 07.
# MAGIC
# MAGIC Caminho principal (testado na Free Edition): Unity Catalog (`databricks-uc`) +
# MAGIC endpoint de Model Serving (Small, scale to zero). O plano B, em lote, fica no fim.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))

import mlflow
from mlflow import MlflowClient
from mlflow.deployments import get_deploy_client

from src.client import endpoint_name, score_with_mlflow
from src.config import load_config
from src.predict import DISCLAIMER, InputValidationError, validate_input

cfg = load_config()
mlflow.set_registry_uri(cfg["mlflow"]["registry_uri"])
MODEL_NAME = cfg["mlflow"]["registered_model_name"]   # ex.: workspace.default.modelo_passos_magicos
ALIAS = cfg["mlflow"]["champion_alias"]
ENDPOINT = endpoint_name(cfg)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Registrar a versão aprovada pelo quality gate (Requisito 5)
# MAGIC Só registrar o run que passou no quality gate do notebook 02.

# COMMAND ----------

RUN_ID = "<run_id do candidato aprovado>"  # TODO: copiar do notebook 02

# mv = mlflow.register_model(f"runs:/{RUN_ID}/model", MODEL_NAME)
# MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
# print(f"Registrado {MODEL_NAME} v{mv.version} com alias '{ALIAS}'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Deploy no Model Serving (Requisito 7)
# MAGIC Cria o endpoint na primeira vez e atualiza a versão servida nas seguintes.
# MAGIC Também dá para fazer pela UI: *Serving > Create serving endpoint*.

# COMMAND ----------

# version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version
# served = {
#     "served_entities": [{
#         "entity_name": MODEL_NAME,
#         "entity_version": str(version),
#         "workload_size": cfg["serving"]["workload_size"],
#         "scale_to_zero_enabled": cfg["serving"]["scale_to_zero_enabled"],
#     }]
# }
# deploy = get_deploy_client("databricks")
# try:
#     deploy.get_endpoint(ENDPOINT)
#     deploy.update_endpoint(endpoint=ENDPOINT, config=served)
# except Exception:
#     deploy.create_endpoint(name=ENDPOINT, config=served)
# TODO: aguardar o endpoint ficar "Ready" na aba Serving antes de chamar.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Inferência no endpoint: entrada válida e inválida (Requisitos 7 e 8)
# MAGIC Dados sintéticos. A validação roda antes da chamada, então uma entrada inválida
# MAGIC nem chega ao endpoint.

# COMMAND ----------

valid = {"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}
invalid = {**valid, "IDA": 15.0, "fase": None}

# resposta = score_with_mlflow([valid])
# print(resposta)        # ex.: {'predictions': [...]}
# print(DISCLAIMER)

try:
    validate_input([invalid], cfg["input_schema"])
except InputValidationError as e:
    print("Entrada rejeitada:", e.errors)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Chamada REST de fora do workspace
# MAGIC URL: `https://<DATABRICKS_HOST>/serving-endpoints/<endpoint>/invocations`.
# MAGIC Host e token vêm de variáveis de ambiente (veja `.env.example` e `src/client.py`).
# MAGIC Nunca cole o token no notebook: use Databricks Secrets.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Log de previsões para monitoramento
# MAGIC TODO: habilitar inference tables no endpoint ou gravar as previsões na tabela
# MAGIC `predictions` (ver `docs/monitoring_plan.md`).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Plano B: inferência em lote (só se o Model Serving ficar indisponível)
# MAGIC Carrega a versão `champion` do registro e pontua um DataFrame. Se usar este caminho,
# MAGIC documentar no README que **não** houve deploy em endpoint.

# COMMAND ----------

# from src.predict import predict
# model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
# display(predict(model, [valid], cfg["input_schema"]))
