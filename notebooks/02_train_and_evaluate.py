# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Treino e avaliação
# MAGIC
# MAGIC **Objetivo:** treinar o baseline e os candidatos com validação adequada (temporal ou
# MAGIC por aluno), registrar tudo no MLflow e aplicar o quality gate definido previamente.
# MAGIC Cobre os Requisitos 3, 4 e 6 e os Entregáveis 03 e 05.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))

import mlflow

from src.config import full_table_name, load_config
from src.evaluate import quality_gate
from src.features import assert_no_leakage, build_preprocessor
from src.train import make_baseline, make_candidate, train_and_log

cfg = load_config()
mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Carregar features e separar treino/validação/teste
# MAGIC TODO: usar separação temporal (ex.: treino em anos anteriores, teste no último ano) ou
# MAGIC GroupKFold por aluno, para evitar vazamento entre anos do mesmo estudante.

# COMMAND ----------

# df = spark.table(full_table_name(cfg, "features")).toPandas()
# feature_cols = cfg["features"]["numeric"] + cfg["features"]["categorical"]
# assert_no_leakage(feature_cols, cfg["features"]["forbidden"] + cfg["problem"]["id_columns"])
# X_train, X_val, X_test, y_train, y_val, y_test = ...  # TODO

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Baseline

# COMMAND ----------

# baseline, base_metrics, base_run = train_and_log(
#     make_baseline(cfg["project"]["random_seed"]), X_train, y_train, X_val, y_val,
#     run_name="baseline", params={"model": "DummyClassifier(prior)"},
# )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Candidatos
# MAGIC TODO: justificar a métrica principal e as complementares; analisar erros e threshold.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Quality gate
# MAGIC Critérios lidos de `configs/config.yaml` (definidos antes do treino).

# COMMAND ----------

# gate_cfg = cfg["quality_gate"]
# gate = quality_gate(cand_metrics, base_metrics, **gate_cfg)
# mlflow.log_dict(gate.__dict__, "quality_gate.json")  # dentro do run do candidato
# display(gate)
