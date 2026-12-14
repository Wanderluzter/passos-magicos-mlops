# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Registro, deploy e inferência
# MAGIC
# MAGIC **Objetivo:** registrar a versão aprovada no Unity Catalog com assinatura, implantar
# MAGIC (Model Serving se disponível) e demonstrar inferência válida e inválida. Cobre os
# MAGIC Requisitos 5, 7, 8 e 9 e os Entregáveis 04, 06 e 07.
# MAGIC
# MAGIC Se Model Serving não estiver disponível na Free Edition, registrar a limitação no
# MAGIC README e demonstrar a alternativa (inferência em lote com o modelo carregado do
# MAGIC registro), **sem alegar que houve deploy em endpoint**.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))

import mlflow

from src.config import load_config
from src.predict import InputValidationError, predict

cfg = load_config()
mlflow.set_registry_uri("databricks-uc")
MODEL_NAME = cfg["mlflow"]["registered_model_name"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Registrar a versão aprovada pelo quality gate

# COMMAND ----------

# RUN_ID = "<run_id do candidato aprovado>"  # TODO
# mv = mlflow.register_model(f"runs:/{RUN_ID}/model", MODEL_NAME)
# from mlflow import MlflowClient
# MlflowClient().set_registered_model_alias(MODEL_NAME, cfg["mlflow"]["champion_alias"], mv.version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Deploy
# MAGIC TODO: criar o endpoint de Model Serving (UI ou SDK) apontando para o alias `champion`,
# MAGIC ou documentar a alternativa usada.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Inferência: entrada válida e inválida (dados sintéticos)

# COMMAND ----------

# model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{cfg['mlflow']['champion_alias']}")
valid = {"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}
invalid = {**valid, "IDA": 15.0, "fase": None}

# display(predict(model, valid, cfg["input_schema"]))
# try:
#     predict(model, invalid, cfg["input_schema"])
# except InputValidationError as e:
#     print(e.errors)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Log de previsões para monitoramento
# MAGIC TODO: gravar previsões na tabela `predictions` (ver `docs/monitoring_plan.md`).
