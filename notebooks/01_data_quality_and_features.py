# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Qualidade dos dados e features
# MAGIC
# MAGIC **Objetivo:** ingerir a base da Passos Mágicos em Delta (bronze), validar qualidade
# MAGIC (tipos, nulos, duplicidades, faixas, distribuição do alvo), gerar a tabela de features
# MAGIC e documentar as transformações. Cobre os Requisitos 1 e 2 e o Entregável 02.
# MAGIC
# MAGIC Pré-requisito: o repositório clonado em *Workspace > Repos* (Git folder) e o arquivo
# MAGIC original carregado no Volume configurado em `configs/config.yaml`.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))  # permite "from src import ..." dentro do Repo

from src.config import full_table_name, load_config
from src.data import ranges_from_schema, run_quality_checks, standardize_columns

cfg = load_config()
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cfg['databricks']['catalog']}.{cfg['databricks']['schema']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Ingestão (bronze)
# MAGIC TODO: ajustar o nome do arquivo e o formato (CSV/Excel) conforme a base oficial.

# COMMAND ----------

RAW_FILE = f"{cfg['databricks']['volume_path']}/<ARQUIVO_DA_BASE>"  # TODO

# Exemplo para Excel via pandas (bases pequenas):
# import pandas as pd
# pdf = standardize_columns(pd.read_excel(RAW_FILE))
# spark.createDataFrame(pdf).write.mode("overwrite").saveAsTable(full_table_name(cfg, "bronze"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Verificações de qualidade
# MAGIC Registrar o relatório como evidência (tabela ou artefato no MLflow).

# COMMAND ----------

# bronze_pdf = spark.table(full_table_name(cfg, "bronze")).toPandas()
# report = run_quality_checks(
#     bronze_pdf,
#     ranges=ranges_from_schema(cfg["input_schema"]),
#     key_columns=cfg["problem"]["id_columns"] + [cfg["problem"]["time_column"]],
#     target=cfg["problem"]["target"],
# )
# display(report.to_dict())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Definição do alvo e do momento da previsão (Requisito 1)
# MAGIC TODO: documentar aqui e em `docs/model_card.md`: alvo, população, unidade de análise,
# MAGIC momento da previsão, hipótese de uso e limitações. Não inventar rótulos.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Tabela de features (silver/gold)
# MAGIC TODO: reorganizar em aluno-ano, aplicar `src.features.build_feature_table`, checar
# MAGIC vazamento com `assert_no_leakage` e gravar em `features`.
