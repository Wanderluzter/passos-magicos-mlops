# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Treino e avaliação
# MAGIC
# MAGIC **Objetivo:** treinar os dois baselines e os candidatos com validação temporal, comparar,
# MAGIC escolher o threshold pelo custo dos erros, analisar calibração e erros, aplicar o quality
# MAGIC gate definido antes do treino e registrar tudo no MLflow.
# MAGIC Cobre os Requisitos 3, 4 e 6 e os Entregáveis 03 e 05.
# MAGIC
# MAGIC **Entrada:** tabela `workspace.default.pede_features` (gold do notebook 01).
# MAGIC **Saída:** runs no experimento `/Shared/passos-magicos-mlops` (não registra no Unity
# MAGIC Catalog; isso é o notebook 03).
# MAGIC
# MAGIC ## Protocolo (fixado em `configs/config.yaml` antes do treino)
# MAGIC
# MAGIC | Etapa | Treino | Avaliação | Para quê |
# MAGIC |---|---|---|---|
# MAGIC | Ajuste de hiperparâmetros | 2022→23, GroupKFold por aluno (5 dobras) | dobras do treino | escolher hiperparâmetros sem tocar na validação |
# MAGIC | Validação | 2022→23 | 2023→24 | comparar modelos, escolher o campeão e o threshold |
# MAGIC | Teste | 2022→24 (treino + validação) | 2024→25 | confirmar o campeão uma única vez |
# MAGIC
# MAGIC - **Baselines:** INDE do ano t e distância do INDE ao corte inferior da Pedra atual
# MAGIC   (regressão logística de uma variável, para ter probabilidade).
# MAGIC - **Candidatos:** regressão logística (todas as features, padronizadas) e gradient boosting
# MAGIC   raso (HistGradientBoosting). Na rodada 2, os mesmos modelos com features derivadas
# MAGIC   (distância ao corte de cima, posição na faixa da Pedra, cada indicador menos o INDE),
# MAGIC   calculadas dentro do Pipeline, e um gradient boosting com restrição monotônica na
# MAGIC   distância ao corte de baixo.
# MAGIC - **Rodadas:** a rodada 1 reprovou no gate. A rodada 2 foi registrada no config (commit
# MAGIC   `dca6181`) antes de rodar, com o mesmo gate. O teste já tinha sido visto na rodada 1,
# MAGIC   então o resultado de teste da rodada 2 pode ser otimista; isso fica registrado no run
# MAGIC   (tag `teste_ja_visto`). Não haverá rodada 3 sobre o mesmo teste.
# MAGIC - **Campeão:** o candidato com maior PR-AUC na validação. Só ele vai ao teste.
# MAGIC - **Threshold:** o maior valor que ainda dá recall ≥ 0,70 na validação (perder um aluno
# MAGIC   que vai cair custa mais que um acompanhamento preventivo a mais). Fica fixo no teste.
# MAGIC - **Quality gate:** bater os dois baselines na validação **e** no teste (detalhes na seção 2).
# MAGIC
# MAGIC Toda a lógica está em `src/train.py` e `src/evaluate.py` (testada no CI com dados
# MAGIC sintéticos). Este notebook só lê a tabela, chama essas funções e mostra os resultados.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,Configuração
import sys
from pathlib import Path

sys.path.append(str(Path.cwd().parent))  # permite "from src import ..." dentro do Git folder

import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from src.config import full_table_name, load_config
from src.evaluate import gate_table
from src.features import TARGET, target_by_split
from src.train import (
    feature_lists,
    find_champion_run,
    git_commit_hash,
    log_experiment,
    plot_calibration,
    plot_confusion,
    plot_curves,
    run_experiment,
)

cfg = load_config()
EXPERIMENT = cfg["mlflow"]["experiment_name"]
mlflow.set_experiment(EXPERIMENT)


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


GIT_COMMIT = databricks_git_commit() or git_commit_hash()
print("Experimento:", EXPERIMENT)
print("Commit do código:", GIT_COMMIT or "desconhecido (o MLflow ainda registra o hash do src)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Carregar a tabela de features
# MAGIC Uma linha por par aluno-ano (t → t+1), com o `split` já definido no notebook 01.
# MAGIC Só as colunas de `features.numeric` e `features.categorical` entram no modelo; RA, gênero
# MAGIC e as colunas do ano t+1 ficam de fora (o código falha se alguma virar feature).

# COMMAND ----------

gold = spark.table(full_table_name(cfg, "features")).toPandas()  # noqa: F821
gold[TARGET] = gold[TARGET].astype("int64")
gold["ano"] = gold["ano"].astype("int64")
numeric, categorical = feature_lists(cfg)  # também checa vazamento
print(f"{len(gold)} pares | {len(numeric)} numéricas + {len(categorical)} categórica(s)")
display(target_by_split(gold))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Critérios do quality gate (definidos antes do treino)
# MAGIC
# MAGIC Fixados no commit `f5f321d` ("Quality gate e protocolo de treino definidos antes do
# MAGIC treino"), antes de rodar este notebook e antes de avaliar qualquer modelo no teste, e
# MAGIC mantidos sem mudança na rodada 2.
# MAGIC O campeão só é promovido se passar em **todos** os critérios, **nas duas etapas**:
# MAGIC
# MAGIC | Critério | Regra | Por quê |
# MAGIC |---|---|---|
# MAGIC | PR-AUC (principal) | ≥ melhor baseline + 0,01 | a classe positiva é minoria (27% a 34%) e o uso é ordenar alunos por risco |
# MAGIC | ROC-AUC | ≥ melhor baseline | não piorar a ordenação geral |
# MAGIC | Recall no threshold | ≥ 0,60 | o objetivo é não deixar passar quem vai cair |
# MAGIC | Brier skill | ≥ 0 | a probabilidade precisa ser melhor que prever sempre a taxa do treino |
# MAGIC
# MAGIC Os baselines são o INDE de t e a distância ao corte inferior. A análise do alvo mostrou
# MAGIC que a distância ao corte é um baseline forte (regressão à média perto do corte), por isso
# MAGIC ela está no gate.

# COMMAND ----------

display(pd.DataFrame([cfg["quality_gate"]]).T.rename(columns={0: "valor"}))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Treinar e comparar
# MAGIC Métrica principal: **PR-AUC**. Complementares: ROC-AUC (ordenação geral), recall e
# MAGIC precisão no threshold (o que a equipe vê na prática), taxa de alerta (quantos alunos
# MAGIC seriam sinalizados) e Brier skill (qualidade da probabilidade).

# COMMAND ----------

res = run_experiment(gold, cfg)
comparison = res.comparison()
display(comparison.round(3))  # noqa: F821
print("Campeão (maior PR-AUC na validação entre os candidatos):", res.champion)
print("Hiperparâmetros (GroupKFold no treino):", res.validation[res.champion].params)

# COMMAND ----------

# DBTITLE 1,Curvas ROC e precisão-recall
fig_list = []
for stage, results in (("validacao", res.validation), ("teste", res.test)):
    for kind in ("roc", "pr"):
        fig_list.append(plot_curves(results, kind, f"{kind.upper()} · {stage}"))
for fig in fig_list:
    display(fig)  # noqa: F821
    plt.close(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Threshold e custo dos erros
# MAGIC
# MAGIC - **Falso negativo:** um aluno que vai cair de Pedra fica sem acompanhamento preventivo.
# MAGIC   É o erro mais caro: a queda pesa na trajetória do aluno e só aparece no PEDE seguinte.
# MAGIC - **Falso positivo:** um aluno recebe atenção extra sem precisar. Custa tempo da equipe e
# MAGIC   pode virar rótulo; por isso o resultado é apresentado como sinal para investigação, não
# MAGIC   como diagnóstico.
# MAGIC
# MAGIC Regra: o maior threshold que ainda dá recall ≥ 0,70 na validação (entre os que pegam 70%
# MAGIC dos alunos que caem, é o que gera menos alertas). O mesmo threshold vale no teste. A
# MAGIC `taxa_alerta` mostra a carga para a equipe: a fração de alunos sinalizados.

# COMMAND ----------

champ_v, champ_t = res.validation[res.champion], res.test[res.champion]
cols = ["threshold", "recall", "precision", "taxa_alerta", "tp", "fp", "fn", "tn"]
display(  # noqa: F821
    pd.DataFrame(
        [{"etapa": "validacao", **champ_v.metrics}, {"etapa": "teste", **champ_t.metrics}]
    )[["etapa", *cols]].round(3)
)
for mr in (champ_v, champ_t):
    fig = plot_confusion(mr.metrics, f"{mr.name} · {mr.eval_window}")
    display(fig)  # noqa: F821
    plt.close(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Calibração
# MAGIC Probabilidade prevista (média da faixa) contra a taxa observada de queda. A taxa de queda
# MAGIC sobe de 27,5% (2023→24) para 34,4% (2024→25), então é esperado o modelo subestimar o
# MAGIC risco no teste: isso é um sinal de drift a acompanhar no monitoramento.

# COMMAND ----------

for stage, table in res.calibration.items():
    display(table.round(3))  # noqa: F821
    fig = plot_calibration(table, f"Calibração · {res.champion} · {stage}")
    display(fig)  # noqa: F821
    plt.close(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Análise de erros e importância das features
# MAGIC Recall, precisão, falsos negativos e falsos positivos por segmento do ano t (Pedra,
# MAGIC distância ao corte, fase, tipo de escola e gênero). Gênero não é feature: entra só para
# MAGIC checar se o modelo erra mais num grupo. Grupos com menos de 20 alunos ficam marcados
# MAGIC como `pequeno` e não sustentam conclusão.
# MAGIC
# MAGIC A importância é por permutação na validação (quanto a PR-AUC cai ao embaralhar a coluna).

# COMMAND ----------

display(res.errors["teste"].round(3))  # noqa: F821

# COMMAND ----------

display(res.errors["validacao"].round(3))  # noqa: F821

# COMMAND ----------

display(res.importance.round(4))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Quality gate

# COMMAND ----------

display(gate_table(res.gate))  # noqa: F821
for stage, det in res.gate.details.items():
    print(
        f"{stage}: PR-AUC {det['candidato']:.3f} contra {det['melhor_baseline_valor']:.3f} "
        f"({det['melhor_baseline']}), ganho {det['ganho']:+.3f} | aprovado: {det['aprovado']}"
    )
print("\nDECISÃO:", "APROVADO para registro" if res.gate.approved else "REPROVADO: não promover")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Registrar no MLflow
# MAGIC
# MAGIC Um run pai `02_treino_e_avaliacao` e runs filhos por modelo e etapa:
# MAGIC
# MAGIC - `validacao_<modelo>`: hiperparâmetros, PR-AUC do CV, métricas `val_*`, matriz de
# MAGIC   confusão, calibração e o modelo.
# MAGIC - `teste_<baseline>` e `teste_<campeão>`: métricas `test_*` na janela 2024→25.
# MAGIC - O run `teste_<campeão>` tem a tag `papel=campeao`, a tag `quality_gate`, o resultado do
# MAGIC   gate, a análise de erros, a importância das features e o **modelo final** (treinado em
# MAGIC   2022→24) com assinatura, exemplo de entrada agregado (medianas, sem dado de aluno) e o
# MAGIC   threshold nos metadados. É esse run que o notebook 03 registra no Unity Catalog.
# MAGIC
# MAGIC Todos os runs levam `git_commit` e `code_sha256` (hash de `src/` e do config).

# COMMAND ----------

parent_run_id = log_experiment(res, cfg, git_commit=GIT_COMMIT)
print("Run pai:", parent_run_id)
print("Run do campeão (teste):", res.champion_test.run_id)
print("Quality gate:", "aprovado" if res.gate.approved else "reprovado")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Próximo passo
# MAGIC O notebook 03 acha o run a registrar com:
# MAGIC
# MAGIC ```python
# MAGIC from src.train import find_champion_run
# MAGIC find_champion_run(cfg["mlflow"]["experiment_name"])  # só devolve campeão aprovado
# MAGIC ```
# MAGIC
# MAGIC Se o gate reprovar, essa chamada devolve `None` e nada é registrado.

# COMMAND ----------

print("Campeão aprovado:", find_champion_run(EXPERIMENT))
print("Último campeão (com ou sem aprovação):")
print(find_champion_run(EXPERIMENT, require_approved=False))
