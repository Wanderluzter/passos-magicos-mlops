# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Registro, deploy e inferência
# MAGIC
# MAGIC **Objetivo:** registrar no Unity Catalog a versão que o quality gate permite promover,
# MAGIC implantá-la num endpoint REST de **Model Serving**, demonstrar inferência válida e
# MAGIC inválida, registrar as previsões e medir drift.
# MAGIC Cobre os Requisitos 5, 7, 8 e 9 e os Entregáveis 04, 06, 07 e 08.
# MAGIC
# MAGIC **O que é servido e por quê.** O quality gate foi fixado antes do treino: o candidato só
# MAGIC é promovido se vencer os dois baselines na validação 2023→24 **e** no teste 2024→25.
# MAGIC Nas rodadas 1 e 2 o campeão (gradient boosting) perdeu da regra da distância ao corte na
# MAGIC validação, então foi **reprovado**, e não haverá rodada 3 sobre o mesmo teste. A versão
# MAGIC servida é a própria regra que venceu: a probabilidade de queda de Pedra calculada a
# MAGIC partir da distância do INDE ao corte inferior da Pedra atual. O gradient boosting também
# MAGIC é registrado, sem alias, com a tag de reprovado e a justificativa, para rastreabilidade.
# MAGIC
# MAGIC | Etapa | Onde ver no workspace |
# MAGIC |---|---|
# MAGIC | Runs do notebook 02 e o run da regra | *Experiments* › `/Shared/passos-magicos-mlops` |
# MAGIC | Modelo registrado, versões, tags e alias `champion` | *Catalog* › `workspace` › `default` › *Models* › `modelo_passos_magicos` |
# MAGIC | Endpoint, estado e logs | *Serving* › `passos_magicos_endpoint` |
# MAGIC | Log de previsões | *Catalog* › `workspace.default.pede_predictions` |
# MAGIC
# MAGIC **Pré-requisitos:** notebook 01 (tabela `pede_features`) e notebook 02 (runs no
# MAGIC experimento) já rodados neste workspace.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,Configuração
import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))  # permite "from src import ..." dentro do Git folder

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.deployments import get_deploy_client

from src.client import endpoint_name, explain, predictions_from_response, score_with_mlflow
from src.config import full_table_name, load_config
from src.features import TARGET
from src.monitoring import drift_report, log_predictions, operational_summary, predictions_log
from src.predict import InputValidationError
from src.serving import (
    RULE_NAME,
    deploy_endpoint,
    fit_rule,
    log_rule_model,
    register_version,
    served_config,
    wait_until_ready,
)
from src.train import code_fingerprint, find_champion_run, git_commit_hash

cfg = load_config()
EXPERIMENT = cfg["mlflow"]["experiment_name"]
MODEL_NAME = cfg["mlflow"]["registered_model_name"]   # workspace.default.modelo_passos_magicos
ALIAS = cfg["mlflow"]["champion_alias"]               # champion
ENDPOINT = endpoint_name(cfg)                          # passos_magicos_endpoint
SCHEMA = cfg["input_schema"]
PRED_TABLE = full_table_name(cfg, "predictions")       # workspace.default.pede_predictions

mlflow.set_registry_uri(cfg["mlflow"]["registry_uri"])  # Unity Catalog
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()
deploy = get_deploy_client("databricks")


def databricks_git_commit() -> str | None:
    """Commit do Git folder pela API de Repos (o .git não fica visível no workspace)."""
    try:
        from databricks.sdk import WorkspaceClient

        ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()  # noqa: F821
        nb_path = ctx.notebookPath().get()
        repo_path = nb_path.rsplit("/notebooks/", 1)[0].removeprefix("/Workspace")
        for repo in WorkspaceClient().repos.list(path_prefix=repo_path):
            if (repo.path or "").removeprefix("/Workspace").rstrip("/") == repo_path.rstrip("/"):
                return repo.head_commit_id
    except Exception as exc:  # fora da Databricks ou sem permissão: segue sem o commit
        print("Commit não lido pela API de Repos:", exc)
    return None


GIT_COMMIT = databricks_git_commit() or git_commit_hash() or "desconhecido"
print("Modelo:", MODEL_NAME, "| alias:", ALIAS, "| endpoint:", ENDPOINT)
print("Commit do código:", GIT_COMMIT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Resultado do quality gate no notebook 02
# MAGIC Os runs são encontrados por nome e tag (não por ID fixo): o run pai mais recente
# MAGIC `02_treino_e_avaliacao` e o run do campeão (tag `papel=campeao`).

# COMMAND ----------

exp = client.get_experiment_by_name(EXPERIMENT)
assert exp is not None, f"Experimento {EXPERIMENT} não existe: rode o notebook 02 antes."
parents = client.search_runs(
    [exp.experiment_id],
    filter_string="attributes.run_name = '02_treino_e_avaliacao'",
    order_by=["attributes.start_time DESC"],
    max_results=1,
)
assert parents, "Nenhum run 02_treino_e_avaliacao: rode o notebook 02 antes."
parent = parents[0]
champion = find_champion_run(EXPERIMENT, require_approved=False, client=client)
assert champion is not None, "Run do campeão não encontrado: rode o notebook 02 antes."

gate_status = parent.data.tags.get("quality_gate")
m = parent.data.metrics
resumo_gate = pd.DataFrame(
    {
        "etapa": ["validação 2023→24", "teste 2024→25"],
        f"PR-AUC {champion['modelo']}": [
            m.get(f"val_{champion['modelo']}_pr_auc"), m.get(f"test_{champion['modelo']}_pr_auc")
        ],
        "PR-AUC regra distância ao corte": [
            m.get("val_baseline_dist_corte_pr_auc"), m.get("test_baseline_dist_corte_pr_auc")
        ],
        "PR-AUC baseline INDE": [m.get("val_baseline_inde_pr_auc"), m.get("test_baseline_inde_pr_auc")],
    }
)
print(f"Run pai: {parent.info.run_id} | campeão: {champion['modelo']} | gate: {gate_status}")
display(resumo_gate)  # noqa: F821

if gate_status == "aprovado":
    raise RuntimeError(
        "O gate aprovou o campeão: este notebook foi escrito para servir a regra porque o gate "
        "reprovou. Se o gate aprovar, registre e sirva o campeão (champion['model_uri'])."
    )

JUSTIFICATIVA = (
    f"Reprovado no quality gate (rodada {parent.data.params.get('rodada', '?')}): "
    "não superou a regra da distância ao corte na validação 2023->24 "
    "(critério: PR-AUC >= melhor baseline + 0,01 na validação e no teste). "
    "Registrado só para rastreabilidade; não é servido."
)
print(JUSTIFICATIVA)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Ajustar a regra servida
# MAGIC Mesmo protocolo do `baseline_dist_corte` do notebook 02: o threshold sai da validação
# MAGIC 2023→24 (maior valor com recall ≥ 0,70) e os coeficientes são reajustados em 2022→24,
# MAGIC como no teste. A regra inteira cabe em quatro números:
# MAGIC
# MAGIC `probabilidade = 1 / (1 + exp(-(intercepto + coef × distância ao corte)))`, e o sinal de
# MAGIC atenção acende quando a probabilidade passa do threshold.

# COMMAND ----------

gold = spark.table(full_table_name(cfg, "features")).toPandas()  # noqa: F821
gold[TARGET] = gold[TARGET].astype("int64")
fit = fit_rule(gold, cfg)
p = fit.params
print(f"intercepto={p.intercept:.4f} coef={p.coef:.4f} threshold={p.threshold:.4f}")
print(
    f"O sinal acende quando o aluno está a menos de {p.distance_for_threshold:.2f} ponto(s) "
    "de INDE do corte de baixo da Pedra atual."
)
metricas = pd.DataFrame(fit.metrics).T[["pr_auc", "roc_auc", "recall", "precision", "taxa_alerta", "brier_skill"]]
display(metricas)  # noqa: F821
# Conferência com o notebook 02 (mesmo número, salvo a versão do scikit-learn)
print("PR-AUC no notebook 02:", m.get("val_baseline_dist_corte_pr_auc"), m.get("test_baseline_dist_corte_pr_auc"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Logar a regra como modelo do MLflow
# MAGIC Um `pyfunc` com assinatura (entrada `inde` e `fase`; saída com probabilidade, sinal,
# MAGIC Pedra atual, leitura e aviso), exemplo de entrada sintético e validação de entrada.
# MAGIC O código de `src/` vai junto com o modelo (`code_paths`).

# COMMAND ----------

logged = log_rule_model(
    fit,
    SCHEMA,
    tags={
        "git_commit": GIT_COMMIT,
        "code_sha256": code_fingerprint(),
        "origem_gate_run_id": parent.info.run_id,
        "candidato_reprovado_run_id": champion["run_id"],
    },
)
print(logged)

# conferência local antes de registrar: carrega como o Model Serving vai carregar
local = mlflow.pyfunc.load_model(logged["model_uri"])
display(local.predict(pd.DataFrame([{"inde": 7.1, "fase": 3}, {"inde": 8.9, "fase": 5}])))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Registrar no Unity Catalog (Requisito 5)
# MAGIC Um modelo, duas versões:
# MAGIC - o **gradient boosting** reprovado, com tags `quality_gate=reprovado` e a justificativa,
# MAGIC   **sem** alias;
# MAGIC - a **regra**, com tags de origem e o alias **`champion`**, que é o que o endpoint serve.
# MAGIC
# MAGIC Rodar de novo não duplica versões: cada run é registrado uma vez.

# COMMAND ----------

gb_version = register_version(
    client,
    MODEL_NAME,
    champion["model_uri"],
    champion["run_id"],
    tags={
        "papel": "candidato_reprovado",
        "quality_gate": "reprovado",
        "modelo": champion["modelo"] or "",
        "justificativa": "perdeu da regra da distância ao corte na validação 2023->24",
        "git_commit": parent.data.tags.get("git_commit", ""),
    },
    description=f"{champion['modelo']}: {JUSTIFICATIVA}",
)
rule_version = register_version(
    client,
    MODEL_NAME,
    logged["model_uri"],
    logged["run_id"],
    tags={
        "papel": "servido",
        "quality_gate": "referencia_vencedora",
        "modelo": RULE_NAME,
        "threshold": f"{p.threshold:.4f}",
        "git_commit": GIT_COMMIT,
        "origem_gate_run_id": parent.info.run_id,
    },
    description=(
        "Regra da distância ao corte inferior da Pedra (regressão logística de uma variável, "
        "ajustada em 2022->24, threshold da validação 2023->24). Venceu os candidatos no quality "
        "gate e é a versão servida. Saída: sinal de apoio, não decisão sobre o estudante."
    ),
)
client.set_registered_model_alias(MODEL_NAME, ALIAS, rule_version.version)
client.update_registered_model(
    MODEL_NAME,
    description=(
        "Risco de queda de Pedra no PEDE do ano seguinte (Passos Mágicos). Alias 'champion' = "
        "versão servida no endpoint. Versões com tag quality_gate=reprovado ficam só para "
        "rastreabilidade."
    ),
)
# get_model_version traz tags e aliases completos (a busca do UC pode omitir)
detalhes = [
    client.get_model_version(MODEL_NAME, v.version)
    for v in client.search_model_versions(f"name='{MODEL_NAME}'")
]
versoes = pd.DataFrame(
    [
        {
            "versao": int(v.version),
            "papel": v.tags.get("papel"),
            "quality_gate": v.tags.get("quality_gate"),
            "modelo": v.tags.get("modelo"),
            "run_id": v.run_id,
            "aliases": ", ".join(getattr(v, "aliases", []) or []),
        }
        for v in detalhes
    ]
).sort_values("versao")
display(versoes)  # noqa: F821
print(f"{MODEL_NAME}@{ALIAS} -> versão {rule_version.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Deploy no Model Serving (Requisito 7)
# MAGIC Cria o endpoint na primeira vez e troca a versão servida nas seguintes. A primeira
# MAGIC subida costuma levar de 10 a 20 minutos; o estado aparece em *Serving*.
# MAGIC Se o workspace recusar um segundo endpoint, apague o endpoint de teste em *Serving*.

# COMMAND ----------

champion_version = client.get_model_version_by_alias(MODEL_NAME, ALIAS).version
acao = deploy_endpoint(deploy, ENDPOINT, served_config(cfg, MODEL_NAME, champion_version))
print(f"Endpoint {ENDPOINT}: {acao} (versão {champion_version})")
wait_until_ready(deploy, ENDPOINT, timeout_s=40 * 60, poll_s=30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Inferência com entrada válida (Requisitos 7 e 8)
# MAGIC Três alunos **sintéticos**: perto do corte de Ágata, no meio de Ametista e no alto de
# MAGIC Topázio. A resposta traz a probabilidade, o sinal de atenção, a Pedra atual, uma leitura
# MAGIC em texto e o aviso de que é sinal de apoio, não decisão.

# COMMAND ----------

validos = [
    {"inde": 6.15, "fase": 2},
    {"inde": 7.75, "fase": 4},
    {"inde": 9.10, "fase": 6},
]
resposta = score_with_mlflow(validos, name=ENDPOINT)
previsoes = predictions_from_response(resposta)
display(pd.DataFrame(previsoes))  # noqa: F821
for entrada, prev in zip(validos, previsoes, strict=True):
    print(entrada, "->", explain(prev), "\n")

log_predictions(
    spark,  # noqa: F821
    predictions_log(validos, previsoes, ENDPOINT, MODEL_NAME, champion_version),
    PRED_TABLE,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Entrada inválida e tratamento de erro (Requisito 7)
# MAGIC Duas camadas:
# MAGIC 1. **No cliente:** a entrada é validada antes de sair (tipos, faixas, campos obrigatórios
# MAGIC    e campos a mais). Nada é enviado.
# MAGIC 2. **No modelo servido:** quem chama o endpoint direto, sem o cliente, recebe **HTTP 400**
# MAGIC    com a lista de erros. Aqui o envio é forçado com `validate=False` para mostrar isso,
# MAGIC    incluindo a regra de escopo (INDE de Quartzo não tem Pedra inferior para onde cair).
# MAGIC Chamadas recusadas também vão para o log, para medir a taxa de erro.

# COMMAND ----------

invalidos = [
    {"inde": 15.0, "fase": 2},                       # fora da faixa 0 a 10
    {"inde": 7.0, "fase": None},                     # campo obrigatório nulo
    {"inde": "7,2", "fase": 3},                      # tipo errado (texto)
    {"inde": 7.0, "fase": 3, "nome": "Aluno X"},     # campo não esperado (dado pessoal)
]
try:
    score_with_mlflow(invalidos, name=ENDPOINT)
except InputValidationError as e:
    print("1) Recusado no cliente, nada foi enviado:")
    for erro in e.errors:
        print("   -", erro)

fora_do_escopo = [{"inde": 5.4, "fase": 2}, {"inde": 7.8, "fase": 11}]  # Quartzo; Casa Mágica
try:
    score_with_mlflow(fora_do_escopo, name=ENDPOINT, validate=False)
except Exception as e:  # o endpoint devolve 400 com a mensagem do modelo
    erro_servidor = str(e)
    print("2) Recusado pelo endpoint:\n  ", erro_servidor[:800])
    log_predictions(
        spark,  # noqa: F821
        predictions_log(fora_do_escopo, None, ENDPOINT, MODEL_NAME, champion_version, error=erro_servidor),
        PRED_TABLE,
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Chamada REST de fora do workspace (cliente de consumo)
# MAGIC URL: `https://<DATABRICKS_HOST>/serving-endpoints/passos_magicos_endpoint/invocations`.
# MAGIC Host e token vêm de variáveis de ambiente (veja `.env.example`); nunca cole o token no
# MAGIC notebook nem no repositório.
# MAGIC
# MAGIC ```bash
# MAGIC export DATABRICKS_HOST=https://<seu-workspace>.cloud.databricks.com
# MAGIC export DATABRICKS_TOKEN=<token pessoal>
# MAGIC python -m src.client --inde 6.15 --fase 2
# MAGIC # ou, sem Python:
# MAGIC curl -s -X POST "$DATABRICKS_HOST/serving-endpoints/passos_magicos_endpoint/invocations" \
# MAGIC   -H "Authorization: Bearer $DATABRICKS_TOKEN" -H "Content-Type: application/json" \
# MAGIC   -d '{"dataframe_records": [{"inde": 6.15, "fase": 2}]}'
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Monitoramento (Requisito 9)
# MAGIC Simulação de um ciclo em produção: as entradas do PEDE 2024 (só `inde` e `fase`, sem
# MAGIC identificador) são enviadas ao endpoint em lotes, como faria a aplicação no fechamento do
# MAGIC ciclo. Depois, com o log:
# MAGIC - **operacional:** volume, taxa de recusa e taxa de alerta;
# MAGIC - **drift:** PSI de `inde`, distância ao corte e probabilidade contra a referência de
# MAGIC   treino (2022→24), com os limites do config (0,1 atenção, 0,2 alerta);
# MAGIC - **qualidade:** quando o PEDE 2025 fecha e o rótulo chega, PR-AUC e recall do período.
# MAGIC
# MAGIC O plano completo (frequência, limites, ações, privacidade) está em `docs/monitoring_plan.md`.

# COMMAND ----------

periodo = gold[gold["split"] == "teste"].reset_index(drop=True)
entradas = periodo[["inde", "fase"]].dropna().astype({"inde": "float64", "fase": "int64"})
entradas = entradas[entradas["fase"] <= SCHEMA["fase"]["max"]]
registros = entradas.to_dict(orient="records")
print(f"{len(registros)} registros do período (de {len(periodo)} pares)")

LOTE = 50
logs = []
for i in range(0, len(registros), LOTE):
    lote = registros[i : i + LOTE]
    try:
        prev = predictions_from_response(score_with_mlflow(lote, name=ENDPOINT))
        logs.append(predictions_log(lote, prev, ENDPOINT, MODEL_NAME, champion_version))
    except Exception as e:  # um lote ruim não derruba o ciclo
        logs.append(predictions_log(lote, None, ENDPOINT, MODEL_NAME, champion_version, error=str(e)))
log_periodo = pd.concat(logs, ignore_index=True)
log_predictions(spark, log_periodo, PRED_TABLE)  # noqa: F821
print(operational_summary(log_periodo))

# COMMAND ----------

ok = log_periodo[log_periodo["status"] == "ok"]
drift = drift_report(
    fit.reference,
    ok,
    ["inde", "dist_corte_inferior", "probabilidade_queda"],
    warning=cfg["monitoring"]["psi_warning_threshold"],
    alert=cfg["monitoring"]["psi_alert_threshold"],
)
display(drift)  # noqa: F821

# COMMAND ----------

# Qualidade quando o rótulo chega (o PEDE do ano seguinte fecha). A ordem do log é a ordem
# das entradas, então o rótulo é ligado pela posição, sem usar identificador de aluno.
from src.evaluate import classification_metrics  # noqa: E402

rotulos = periodo.loc[entradas.index, TARGET].to_numpy()
ok_mask = (log_periodo["status"] == "ok").to_numpy()
qualidade = classification_metrics(
    rotulos[ok_mask], ok["probabilidade_queda"].to_numpy(), p.threshold
)
display(pd.DataFrame([qualidade])[["pr_auc", "roc_auc", "recall", "precision", "taxa_alerta"]])  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Log de previsões no Unity Catalog

# COMMAND ----------

display(  # noqa: F821
    spark.sql(  # noqa: F821
        f"""
        SELECT date(scored_at) AS dia, model_version, status, count(*) AS registros,
               round(avg(cast(sinal_de_atencao AS int)), 3) AS taxa_alerta,
               round(avg(probabilidade_queda), 3) AS prob_media
        FROM {PRED_TABLE}
        GROUP BY 1, 2, 3 ORDER BY 1 DESC, 2, 3
        """
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Plano B: inferência em lote (só se o Model Serving ficar indisponível)
# MAGIC Carrega a versão `champion` do Unity Catalog e pontua um DataFrame no próprio notebook.
# MAGIC Se este for o único caminho usado, o README precisa dizer que **não** houve deploy em
# MAGIC endpoint.

# COMMAND ----------

lote_b = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
display(lote_b.predict(pd.DataFrame(validos)))  # noqa: F821
