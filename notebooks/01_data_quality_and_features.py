# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Qualidade dos dados e features
# MAGIC
# MAGIC **Objetivo:** ingerir a base PEDE da Passos Mágicos em Delta (bronze), padronizar e
# MAGIC validar (silver), montar os pares aluno-ano com o alvo (gold) e registrar o relatório de
# MAGIC qualidade. Cobre os Requisitos 1 e 2 e o Entregável 02.
# MAGIC
# MAGIC | Camada | Tabela (`workspace.default`) | Conteúdo |
# MAGIC |---|---|---|
# MAGIC | bronze | `pede_bronze` | as 4 abas como vieram (texto), colunas com nome saneado + `ano` |
# MAGIC | bronze | `pede_bronze_colunas` | nome original de cada coluna x nome na bronze |
# MAGIC | silver | `pede_silver` | uma linha por aluno-ano, nomes iguais entre anos, tipos numéricos, sem nome/avaliadores/escola |
# MAGIC | silver | `pede_ligacao_ra` | ligação dos RA renumerados em 2025 aos RA de 2024 |
# MAGIC | gold | `pede_features` | pares t → t+1 com split, features do ano t e o alvo `queda_pedra` |
# MAGIC | — | `pede_qualidade` | todas as checagens (etapa, escopo, checagem, coluna, valor) |
# MAGIC
# MAGIC ## ⚠️ Passo manual antes de rodar
# MAGIC 1. Rode a célula **Configuração** abaixo uma vez: ela cria o Volume
# MAGIC    `workspace.default.raw` (caminho em `configs/config.yaml`, chave `databricks.volume_path`).
# MAGIC 2. Em **Catalog > workspace > default > Volumes > raw**, clique em **Upload to this volume**
# MAGIC    e envie o arquivo **`BASE DE DADOS PEDE - DATATHON.xlsx`** com esse nome exato
# MAGIC    (origem: repositório público FIAP/Pos_Tech_DTAT, pasta "Fase 5/Datathon").
# MAGIC 3. Rode o notebook inteiro (**Run all**).
# MAGIC
# MAGIC A base fica só no Volume e nas tabelas do workspace. Ela **não** vai para o GitHub.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,Configuração
import os
import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))  # permite "from src import ..." dentro do Git folder

from src.config import full_table_name, load_config
from src.data import read_pede_workbook, spark_ready
from src.features import TARGET, assert_no_leakage, feature_columns, target_by_split
from src.pipeline import run_data_pipeline

cfg = load_config()
db = cfg["databricks"]
catalog, schema = db["catalog"], db["schema"]
volume_name = db["volume_path"].rstrip("/").split("/")[-1]
RAW_FILE = f"{db['volume_path']}/{cfg['data']['raw_file']}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume_name}")

if not os.path.exists(RAW_FILE):
    raise FileNotFoundError(
        f"Arquivo não encontrado: {RAW_FILE}\n"
        f"Suba o .xlsx em Catalog > {catalog} > {schema} > Volumes > {volume_name} "
        "(Upload to this volume) com esse nome e rode de novo."
    )
print("Arquivo de entrada:", RAW_FILE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Leitura e processamento
# MAGIC A lógica está em `src/data.py`, `src/features.py` e `src/pipeline.py` (pandas, testada no
# MAGIC CI). Aqui o Spark só grava as tabelas Delta.

# COMMAND ----------

sheets = read_pede_workbook(RAW_FILE)
out = run_data_pipeline(sheets, cfg)
print({ano: df.shape for ano, df in sheets.items()})
print("bronze:", out.bronze.shape, "| silver:", out.silver.shape, "| gold:", out.gold.shape)

# COMMAND ----------


def write_delta(pdf, table_key: str, comment: str) -> str:
    """Grava um DataFrame pandas como tabela Delta gerenciada (sobrescreve)."""
    name = full_table_name(cfg, table_key)
    clean, ddl = spark_ready(pdf)
    sdf = spark.createDataFrame(clean, schema=ddl)
    (
        sdf.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(name)
    )
    spark.sql(f"COMMENT ON TABLE {name} IS '{comment}'")
    print(f"{name}: {sdf.count()} linhas")
    return name


quality = out.quality


def q(etapa: str):
    """Checagens de uma etapa (bronze, silver ou gold)."""
    return quality[quality["etapa"] == etapa].drop(columns="etapa")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Bronze: base original

# COMMAND ----------

write_delta(out.bronze, "bronze", "Base PEDE 2022-2025 como veio do xlsx (texto)")
write_delta(out.bronze_columns, "bronze_columns", "Nome original x nome saneado na bronze")

# COMMAND ----------

# DBTITLE 1,Achados na base original (por aba)
bronze_q = q("bronze")
display(
    bronze_q[bronze_q["coluna"].isna()].pivot(index="escopo", columns="checagem", values="valor")
)
display(
    bronze_q[bronze_q["checagem"] == "nulos"].pivot(
        index="coluna", columns="escopo", values="valor"
    )
)
display(bronze_q[(bronze_q["checagem"] == "fora_de_0_a_10") & (bronze_q["valor"] > 0)])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Silver: aluno-ano padronizado
# MAGIC
# MAGIC Transformações (todas em `src/data.py`):
# MAGIC - **Nomes iguais entre anos:** `Matem`/`Mat` → `mat`, `Defas`/`Defasagem` → `defasagem`,
# MAGIC   `INDE 22`/`INDE 2023` → `inde`, `Idade 22`/`Idade` → `idade` etc.
# MAGIC - **Idade:** em 2023 parte das idades veio formatada como data (`1900-01-11` = 11 anos);
# MAGIC   convertida e marcada em `idade_era_data`.
# MAGIC - **Fase:** `ALFA` → 0, `FASE 3` → 3, códigos de turma de 2024/2025 (`4M`, `11A`) → número.
# MAGIC - **Pedra:** recalculada pelo INDE com os cortes 6, 7 e 8 (`pedra_ord`: Quartzo 0 … Topázio 3),
# MAGIC   o que resolve `INCLUIR` e vazios. A Pedra registrada fica em `pedra_registrada`.
# MAGIC - **Indicadores (0 a 10):** valores até 0,05 além da borda (ex.: IPV 10,01) viram a borda;
# MAGIC   além disso viram nulo.
# MAGIC - **RA de 2025:** a aba renumerou os alunos. `ra_harmonizado` liga 2025 a 2024 pelo
# MAGIC   `INDE 24` registrado na aba de 2025 + gênero, só quando o par é único.
# MAGIC - **Ano de ingresso:** de 2024 em diante a base grava 2021 para quem entrou em 2021 ou antes;
# MAGIC   usa-se o menor ano já registrado para o aluno **até** o ano da linha (sem olhar o futuro).
# MAGIC - **Fora da silver:** nome, data de nascimento, avaliadores, escola, turma e as colunas
# MAGIC   vazias de 2023 em diante (Atingiu PV, Indicado, recomendações, destaques).

# COMMAND ----------

write_delta(out.silver, "silver", "PEDE aluno-ano padronizado, sem identificadores pessoais")
write_delta(out.ra_links, "ra_links", "Ligacao RA 2025 -> RA 2024 por INDE 24 + genero")
display(q("silver"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Gold: pares aluno-ano com o alvo (Requisito 1)
# MAGIC
# MAGIC | Item | Definição |
# MAGIC |---|---|
# MAGIC | Alvo | `queda_pedra = 1` se a Pedra em t+1 for inferior à Pedra em t |
# MAGIC | População | avaliados (INDE) em t e t+1, fora de Quartzo em t, fora da Casa Mágica (fase 11) |
# MAGIC | Unidade | par aluno-ano (t → t+1) |
# MAGIC | Momento da previsão | fechamento do PEDE do ano t; só features do ano t ou anteriores |
# MAGIC | Split temporal | treino 2022→23, validação 2023→24, teste 2024→25 (`split`) |
# MAGIC | Grupo para validação cruzada | `ra` (RA harmonizado) |
# MAGIC
# MAGIC `inde_t1` e `pedra_ord_t1` ficam na tabela só para auditoria e análise de erros: estão em
# MAGIC `features.forbidden` e o código falha se entrarem como feature.

# COMMAND ----------

features = feature_columns(cfg)
assert_no_leakage(features, cfg["features"]["forbidden"] + cfg["problem"]["id_columns"])
assert TARGET in out.gold.columns

write_delta(out.gold, "features", "Pares PEDE t->t+1: features do ano t e alvo queda_pedra")
display(target_by_split(out.gold))

gold_q = q("gold")
display(
    gold_q[gold_q["escopo"] != "todos"].pivot_table(
        index="escopo", columns="checagem", values="valor"
    )
)
display(gold_q[gold_q["escopo"] == "todos"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Relatório de qualidade
# MAGIC Grava todas as checagens como evidência e interrompe o pipeline se a silver ou a gold
# MAGIC tiverem duplicatas ou valores fora da faixa.

# COMMAND ----------

write_delta(quality, "quality", "Checagens de qualidade da etapa de dados (notebook 01)")

if not out.passed:
    raise ValueError("Checagens de qualidade reprovadas: veja a tabela pede_qualidade.")
print("Checagens de qualidade aprovadas.")

# COMMAND ----------

# DBTITLE 1,Evidência no MLflow
import mlflow

mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
with mlflow.start_run(run_name="01_dados_e_features"):
    mlflow.log_params(
        {
            "arquivo": cfg["data"]["raw_file"],
            "pedra_cuts": str(cfg["data"]["pedra_cuts"]),
            "n_features": len(features),
        }
    )
    mlflow.log_text("\n".join(features), "features.txt")
    for r in target_by_split(out.gold).itertuples():
        mlflow.log_metrics({f"{r.split}_n": r.n, f"{r.split}_taxa_alvo": r.taxa})
    mlflow.log_dict({"checagens": quality.to_dict(orient="records")}, "pede_qualidade.json")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Próximo passo
# MAGIC `02_train_and_evaluate`: ler `pede_features`, treinar com `split == "treino"` (GroupKFold
# MAGIC por `ra`), comparar com os baselines **INDE de t** e **distância ao corte inferior**
# MAGIC (`dist_corte_inferior`) na validação e no teste, e aplicar o quality gate.
# MAGIC
# MAGIC Atenção: `ipp` não existe em 2022 (fica todo nulo no treino 2022→23) e `inde_anterior`
# MAGIC também é nulo em 2022 (a aba não traz o INDE de 2021).
