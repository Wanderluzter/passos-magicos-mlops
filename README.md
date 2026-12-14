# Tech Challenge 5 · Datathon Passos Mágicos (MLOps na Databricks)

Pipeline de Machine Learning reproduzível, construído na **Databricks Free Edition**, para
estimar um resultado educacional a partir dos dados da Associação Passos Mágicos.
Projeto do **Datathon da Fase 5 (Tech Challenge 5) da Pós Tech FIAP**.

O ciclo completo coberto pelo projeto:

**dados → features → treino → avaliação → registro → deploy → inferência → monitoramento**

> **Uso responsável:** as previsões são sinais de apoio à investigação pedagógica. Não são
> rótulos definitivos sobre um estudante e não substituem a avaliação humana.

> **Status:** estrutura inicial. Alvo, métricas, resultados e versão do modelo ainda estão
> **a definir** e serão preenchidos conforme o projeto avança.

---

## Sumário
- [Problema](#problema)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como reproduzir](#como-reproduzir)
- [Requisitos obrigatórios](#requisitos-obrigatórios)
- [Entregáveis](#entregáveis)
- [Limitações do ambiente](#limitações-do-ambiente)
- [Segurança e privacidade](#segurança-e-privacidade)

## Problema

| Item | Definição |
|---|---|
| Objetivo | A DEFINIR |
| Variável-alvo | A DEFINIR (candidata inicial: resultado ligado ao ponto de virada, IPV, ou a acompanhamento adicional, só se houver rótulo observável) |
| População | A DEFINIR |
| Unidade de análise | A DEFINIR (ex.: aluno-ano) |
| Momento da previsão | A DEFINIR |
| Métrica principal | A DEFINIR |
| Limitações | Ver [`docs/model_card.md`](docs/model_card.md) |

Indicadores da base: IAN, IDA, IEG, IAA, IPS, IPP, IPV e INDE, além de ano e fase
(conferir nomes e definições no dicionário de dados).

## Estrutura do repositório

```
tech-challenge-5-datathon/
├── README.md
├── Makefile                  # atalhos: install, test, lint, clean
├── pyproject.toml            # metadados do pacote, pytest e ruff
├── requirements.txt          # dependências de execução
├── requirements-dev.txt      # + pytest, ruff
├── .env.example              # variáveis de ambiente (sem segredos)
├── configs/
│   └── config.yaml           # tabelas, MLflow, esquema de entrada, quality gate
├── data/                     # só .gitkeep: dados nunca vão para o Git
│   ├── raw/  interim/  processed/  external/
├── notebooks/                # notebooks Databricks (formato source .py)
│   ├── 01_data_quality_and_features.py
│   ├── 02_train_and_evaluate.py
│   └── 03_register_and_inference.py
├── src/
│   ├── config.py             # leitura do config
│   ├── data.py               # ingestão e verificações de qualidade
│   ├── features.py           # features, pré-processamento, guarda contra vazamento
│   ├── train.py              # baseline, candidatos, log no MLflow
│   ├── evaluate.py           # métricas e quality gate
│   ├── predict.py            # validação de entrada e inferência
│   ├── client.py             # cliente do endpoint de Model Serving (mlflow ou REST)
│   └── monitoring.py         # PSI / drift e log de previsões
├── tests/
│   ├── test_input_validation.py
│   ├── test_data_quality.py
│   ├── test_quality_gate.py
│   └── test_client.py
├── docs/
│   ├── architecture.md
│   ├── model_card.md
│   ├── monitoring_plan.md
│   └── entregaveis.txt       # modelo do TXT de entrega
├── models/                   # artefatos locais (ignorados pelo Git)
└── reports/figures/          # gráficos para relatório e apresentação
```

## Como reproduzir

### 1. Localmente (testes e desenvolvimento)

```bash
git clone https://github.com/Wanderluzter/tech-challenge-5-datathon.git
cd tech-challenge-5-datathon
python -m venv .venv && source .venv/bin/activate
make install-dev
make test
```

Para rodar com a base, baixe os arquivos do
[repositório oficial do case](https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon)
e coloque em `data/raw/` (a pasta é ignorada pelo Git).

### 2. Na Databricks Free Edition

1. Crie a conta em https://www.databricks.com/learn/free-edition.
2. Em **Workspace**, crie um **Git folder** apontando para este repositório.
3. Em **Catalog**, crie o schema e um Volume (nomes em `configs/config.yaml`) e faça
   upload da base original para o Volume.
4. Rode os notebooks em ordem:
   1. `01_data_quality_and_features`: ingestão em Delta, qualidade e features.
   2. `02_train_and_evaluate`: baseline, candidatos, MLflow e quality gate.
   3. `03_register_and_inference`: registro no Unity Catalog, deploy e inferência.
5. Para consumir um endpoint de fora do workspace, copie `.env.example` para `.env`,
   preencha localmente e rode `python -m src.client`.

## Requisitos obrigatórios

| # | Requisito | Onde está | Status |
|---|---|---|---|
| 1 | Definição do problema e do alvo | `docs/model_card.md`, notebook 01 | ☐ |
| 2 | Qualidade e preparação dos dados | `src/data.py`, notebook 01 | ☐ |
| 3 | Baseline e comparação de modelos | `src/train.py`, `src/evaluate.py`, notebook 02 | ☐ |
| 4 | Experimentos com MLflow | `src/train.py`, notebook 02 | ☐ |
| 5 | Registro e versionamento | notebook 03 | ☐ |
| 6 | Quality gate | `configs/config.yaml`, `src/evaluate.py`, notebook 02 | ☐ |
| 7 | Deploy e inferência (com entrada inválida) | `src/predict.py`, notebook 03, testes | ☐ |
| 8 | Consumo demonstrável | `src/client.py`, notebook 03 | ☐ |
| 9 | Monitoramento e governança | `src/monitoring.py`, `docs/monitoring_plan.md` | ☐ |
| 10 | Reprodutibilidade | este README, `Makefile`, CI, `.gitignore` | ☐ |

## Entregáveis

| # | Entregável | Evidência | Status |
|---|---|---|---|
| 01 | Repositório GitHub | link deste repositório | ☐ |
| 02 | Pipeline de dados e features | notebook 01 + tabelas Delta + relatório de qualidade | ☐ |
| 03 | Experimentos MLflow | link/capturas dos runs | ☐ |
| 04 | Modelo registrado | nome, versão e assinatura no UC | ☐ |
| 05 | Quality gate documentado | critérios, comparação e decisão | ☐ |
| 06 | Deploy e inferência | endpoint ou alternativa, entrada e saída reais | ☐ |
| 07 | Aplicação ou cliente de consumo | `src/client.py` / notebook 03 | ☐ |
| 08 | Monitoramento e governança | `docs/monitoring_plan.md` | ☐ |
| 09 | Relatório técnico e apresentação | PPT ou PDF em `reports/` | ☐ |
| 10 | Vídeo demonstrativo (até 5 min) | link do vídeo | ☐ |

O modelo do TXT de entrega está em [`docs/entregaveis.txt`](docs/entregaveis.txt).

## Limitações do ambiente

A disponibilidade de recursos varia na Free Edition. O que foi verificado no workspace:

| Recurso | Disponível? | Como é usado |
|---|---|---|
| Unity Catalog | Sim | Catálogo `workspace`, schema `default` (configurável) |
| Registro de modelos | Sim, no UC (`databricks-uc`) | `workspace.default.<modelo>` com alias `champion` |
| Model Serving | Sim (Small, scale to zero) | Endpoint REST com a versão aprovada |
| Jobs agendados | A VERIFICAR | |

### Deploy e consumo

O deploy principal é um endpoint de **Model Serving** servindo a versão do modelo registrada
no Unity Catalog. A inferência é feita em:

```
https://<DATABRICKS_HOST>/serving-endpoints/<endpoint>/invocations
```

com corpo `{"dataframe_records": [{...}]}`. Dentro do workspace:

```python
from mlflow.deployments import get_deploy_client
client = get_deploy_client("databricks")
client.predict(endpoint="<endpoint>", inputs={"dataframe_records": [{...}]})
```

De fora do workspace, use `python -m src.client` com `DATABRICKS_HOST` e `DATABRICKS_TOKEN`
definidos como variáveis de ambiente. O nome do endpoint fica em `configs/config.yaml`
(`serving.endpoint_name`) ou em `SERVING_ENDPOINT_NAME`.

**Plano B:** se o endpoint ficar indisponível, o notebook 03 traz a inferência em lote com o
modelo carregado do registro. Nesse caso a entrega registra que não houve deploy em endpoint.

## Segurança e privacidade

- Nenhum token, senha ou credencial no código ou nos notebooks: use Databricks Secrets ou
  variáveis de ambiente (veja `.env.example`).
- Nenhum dado de estudante no repositório: `data/` só guarda `.gitkeep`.
- Exemplos de inferência usam dados sintéticos.
- Identificadores diretos nunca são usados como feature.
