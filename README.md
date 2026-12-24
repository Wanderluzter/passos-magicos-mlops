# Tech Challenge 5 · Datathon Passos Mágicos (MLOps na Databricks)

Pipeline de Machine Learning reproduzível, construído na **Databricks Free Edition**, para
estimar um resultado educacional a partir dos dados da Associação Passos Mágicos.
Projeto do **Datathon da Fase 5 (Tech Challenge 5) da Pós Tech FIAP**.

O ciclo completo coberto pelo projeto:

**dados → features → treino → avaliação → registro → deploy → inferência → monitoramento**

> **Uso responsável:** as previsões são sinais de apoio à investigação pedagógica. Não são
> rótulos definitivos sobre um estudante e não substituem a avaliação humana.

> **Status:** dados (notebook 01), treino e avaliação (notebook 02) e registro, deploy e
> inferência (notebook 03) prontos no código. Os candidatos foram **reprovados** no quality gate
> nas duas rodadas, então a versão servida é a regra que venceu: a distância do INDE ao corte
> inferior da Pedra (ver [Registro, deploy e consumo](#registro-deploy-e-consumo)).

---

## Sumário
- [Problema](#problema)
- [Dados](#dados)
- [Treino e avaliação](#treino-e-avaliação)
- [Registro, deploy e consumo](#registro-deploy-e-consumo)
- [Monitoramento](#monitoramento)
- [Página de demonstração](#página-de-demonstração)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como reproduzir](#como-reproduzir)
- [Requisitos obrigatórios](#requisitos-obrigatórios)
- [Entregáveis](#entregáveis)
- [Limitações do ambiente](#limitações-do-ambiente)
- [Segurança e privacidade](#segurança-e-privacidade)

## Problema

| Item | Definição |
|---|---|
| Objetivo | Apontar, logo após o fechamento do PEDE, quais alunos têm mais chance de cair de Pedra no ano seguinte, para priorizar acompanhamento preventivo |
| Variável-alvo | `queda_pedra = 1` se a Pedra em t+1 for inferior à Pedra em t (Quartzo < Ágata < Ametista < Topázio; cortes de INDE 6, 7 e 8) |
| População | Alunos avaliados (com INDE) em t e t+1, fora de Quartzo em t e fora da Casa Mágica (fase 11, INDE com outra fórmula) |
| Unidade de análise | Par aluno-ano (t → t+1) |
| Momento da previsão | Fechamento do PEDE do ano t: só entram dados do ano t ou anteriores |
| Validação | Temporal: treino 2022→23, validação 2023→24, teste 2024→25; GroupKFold por aluno no treino |
| Métrica principal | PR-AUC (complementares: ROC-AUC, recall e precisão no threshold, taxa de alerta, Brier) |
| Baselines obrigatórios | INDE de t e distância do INDE ao corte inferior da Pedra atual |
| Limitações | Ver [`docs/model_card.md`](docs/model_card.md) |

## Dados

Base: `BASE DE DADOS PEDE - DATATHON.xlsx`, do
[repositório oficial do case](https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon)
(abas PEDE2022 a PEDE2025). A base **não** é versionada aqui.

| Camada | Tabela Delta | Conteúdo |
|---|---|---|
| bronze | `pede_bronze` | as 4 abas como vieram (texto), colunas com nome saneado + `ano` |
| bronze | `pede_bronze_colunas` | nome original x nome na bronze |
| silver | `pede_silver` | aluno-ano, nomes iguais entre anos, tipos numéricos, sem nome, avaliadores, escola e turma |
| silver | `pede_ligacao_ra` | ligação dos RA renumerados em 2025 aos RA de 2024 |
| gold | `pede_features` | pares t → t+1 com `split`, features do ano t e o alvo |
| — | `pede_qualidade` | todas as checagens de qualidade |

Resultado das checagens com a base completa:

| Aba | Alunos | Achados na origem |
|---|---|---|
| PEDE2022 | 860 | sem IPP; Inglês com 577 nulos |
| PEDE2023 | 1.014 | 83 sem INDE/Pedra; 399 idades gravadas como data; 26 IPV acima de 10 (até 10,01) |
| PEDE2024 | 1.156 | 102 sem INDE; Pedra "INCLUIR" em 38; 122 IAA acima de 10 (até 10,002); ano de ingresso truncado em 2021 |
| PEDE2025 | 1.062 | RA renumerado (727 de 754 alunos com histórico religados a 2024); Casa Mágica (fase 11) |

| Par | Na população | Caíram de Pedra | Taxa | Split |
|---|---|---|---|---|
| 2022→2023 | 522 | 146 | 28,0% | treino |
| 2023→2024 | 636 | 175 | 27,5% | validação |
| 2024→2025 | 657 | 226 | 34,4% | teste |

Sem RA ou chave aluno-ano duplicados, sem valores fora da faixa depois da limpeza. A Pedra
recalculada pelo INDE bate com a registrada em 97,4% (2022), 100% (2023 e 2024) e 99,6% (2025).

Principais regras (detalhes em `src/data.py`, `src/features.py` e no notebook 01):

- Pedra recalculada pelo INDE com os cortes 6, 7 e 8 (resolve "INCLUIR" e vazios).
- Indicadores até 0,05 acima ou abaixo da faixa 0-10 viram a borda; além disso, nulo.
- RA de 2025 religado a 2024 pelo "INDE 24" da própria aba + gênero, só com par único.
- Ano de ingresso: menor valor já registrado para o aluno até o ano da linha (2024 e 2025
  gravam 2021 para quem entrou antes).
- Features só do ano t ou anteriores; `inde_t1` e `pedra_ord_t1` ficam na gold só para
  auditoria e estão em `features.forbidden` (o código falha se virarem feature).
- `ipp` não existe em 2022 e `inde_anterior` é nulo em 2022 (a aba não traz o INDE de 2021).

Para rodar localmente (só agregados são impressos):

```bash
python -m src.pipeline "data/raw/BASE DE DADOS PEDE - DATATHON.xlsx"
```

## Treino e avaliação

Notebook 02, `src/train.py` e `src/evaluate.py`. Protocolo e quality gate ficam em
`configs/config.yaml` e foram fixados no commit `f5f321d`, antes do treino.

- **Hiperparâmetros:** GroupKFold por aluno (5 dobras) dentro do treino 2022→23.
- **Validação 2023→24:** os dois baselines e os candidatos treinados em 2022→23. O campeão é o
  candidato de maior PR-AUC.
- **Teste 2024→25:** só o campeão e os baselines, retreinados em 2022→24, avaliados uma vez.
- **Threshold:** maior valor com recall ≥ 0,70 na validação, fixo no teste (perder um aluno que
  vai cair custa mais que um acompanhamento a mais).
- **Quality gate:** PR-AUC ≥ melhor baseline + 0,01, ROC-AUC ≥ melhor baseline, recall ≥ 0,60
  e Brier skill ≥ 0, na validação **e** no teste.
- **Rodadas:** rodada 1 com regressão logística e gradient boosting raso. Rodada 2 (registrada
  no config no commit `dca6181`, antes de rodar, com o mesmo gate) acrescenta features
  derivadas dentro do Pipeline e um gradient boosting monotônico. O teste já tinha sido visto
  na rodada 1, e isso fica registrado (tag `teste_ja_visto` no MLflow).

Resultado com a base completa (14/12/2026, scikit-learn 1.10):

| Etapa | Modelo | ROC-AUC | PR-AUC | Recall | Precisão | Sinalizados |
|---|---|---|---|---|---|---|
| Validação | baseline INDE | 0,510 | 0,279 | 0,70 | 0,28 | 69% |
| Validação | baseline distância ao corte | **0,661** | **0,405** | 0,70 | 0,36 | 54% |
| Validação | regressão logística | 0,628 | 0,334 | 0,70 | 0,36 | 54% |
| Validação | gradient boosting | 0,604 | 0,366 | 0,70 | 0,33 | 60% |
| Validação | regressão logística + derivadas | 0,647 | 0,349 | 0,70 | 0,38 | 51% |
| Validação | gradient boosting + derivadas (campeão) | 0,640 | 0,386 | 0,70 | 0,34 | 58% |
| Validação | gradient boosting monotônico | 0,645 | 0,376 | 0,70 | 0,34 | 56% |
| Teste | baseline INDE | 0,418 | 0,285 | 0,81 | 0,34 | 82% |
| Teste | baseline distância ao corte | 0,652 | 0,485 | 0,64 | 0,44 | 50% |
| Teste | gradient boosting + derivadas (campeão) | **0,676** | **0,520** | 0,75 | 0,45 | 58% |

**Quality gate: reprovado nas duas rodadas.** O campeão passa no teste, mas perde da distância
ao corte na validação, quando treina só com 522 pares de 2022→23. Nenhum modelo treinado é
promovido. Detalhes, análise de erros e calibração em [`docs/model_card.md`](docs/model_card.md).

No MLflow (experimento `/Shared/passos-magicos-mlops`): run pai `02_treino_e_avaliacao`,
runs filhos `validacao_<modelo>` e `teste_<modelo>`. O run do campeão tem a tag
`papel=campeao`, a tag `quality_gate` e o modelo com assinatura e exemplo de entrada
agregado. Para achá-lo: `src.train.find_champion_run(experimento)` (por padrão só devolve
campeão aprovado).

Para rodar localmente (MLflow num diretório temporário fora do repositório; só agregados na
tela):

```bash
python -m src.train "data/raw/BASE DE DADOS PEDE - DATATHON.xlsx"
```

Os números da tabela saíram do scikit-learn 1.10; outras versões mudam um pouco o gradient
boosting (com o 1.5.2 o campeão da rodada 2 é o monotônico: validação PR-AUC 0,395, teste
0,561), sem mudar a decisão do gate.

## Registro, deploy e consumo

Notebook 03, `src/serving.py` e `src/client.py`.

**O que é servido.** Pelo gate, nenhum modelo treinado pode ser promovido. A versão servida é a
referência que venceu na validação: a probabilidade de queda de Pedra calculada pela distância
do INDE ao corte inferior da Pedra atual (regressão logística de uma variável, ajustada em
2022→24 com o threshold da validação). Ela cabe em quatro números e vai para o MLflow como um
modelo `pyfunc` com validação de entrada e saída explicada:

| | Valor (base completa) |
|---|---|
| Fórmula | `prob = 1 / (1 + exp(-(-0,077 - 1,877 × distância ao corte)))` |
| Threshold | 0,245 (recall ≥ 0,70 na validação): o sinal acende a menos de 0,56 ponto do corte |
| Validação 2023→24 | PR-AUC 0,405 · ROC-AUC 0,661 · recall 0,70 |
| Teste 2024→25 | PR-AUC 0,485 · ROC-AUC 0,652 · recall 0,64 |

**Registro no Unity Catalog** (`workspace.default.modelo_passos_magicos`): duas versões.
O gradient boosting campeão do notebook 02 fica registrado **sem alias**, com as tags
`quality_gate=reprovado` e `papel=candidato_reprovado` e a justificativa na descrição. A regra
fica com o alias **`champion`** e as tags de origem (`origem_gate_run_id`, `git_commit`,
`threshold`). Os runs são achados por nome e tag, não por ID fixo.

**Deploy:** endpoint de Model Serving `passos_magicos_endpoint` (Small, scale to zero), criado ou
atualizado pelo notebook com `mlflow.deployments`, que espera o estado READY.

**Entrada e saída** (`input_schema` do config):

```json
{"dataframe_records": [{"inde": 6.15, "fase": 2}]}
```

```json
{"predictions": [{"pedra_atual": "Ágata", "dist_corte_inferior": 0.15,
  "probabilidade_queda": 0.4114, "sinal_de_atencao": true, "threshold": 0.2451,
  "leitura": "Ágata, 0.15 ponto(s) acima do corte de baixo da faixa. Risco de queda acima do limite de atenção (41%).",
  "modelo": "regra_distancia_corte",
  "aviso": "Sinal de apoio à investigação pedagógica. Não é um rótulo definitivo sobre o estudante e não substitui a avaliação da equipe."}]}
```

**Entradas inválidas** são recusadas em duas camadas: o cliente valida antes de enviar (tipos,
faixas, obrigatórios, campos a mais), e o modelo servido valida de novo e devolve **HTTP 400**
com a lista de erros para quem chamar o endpoint direto. Também são recusados INDE de Quartzo
(não há Pedra inferior) e fase 11 (Casa Mágica).

**Consumo:** dentro do workspace, `src.client.score_with_mlflow([...])`; de fora,
`python -m src.client --inde 6.15 --fase 2` com `DATABRICKS_HOST` e `DATABRICKS_TOKEN` em
variáveis de ambiente, ou `curl` (exemplo no notebook 03, seção 8).

## Monitoramento

Cada chamada vai para a tabela Delta `workspace.default.pede_predictions` (sem identificador de
aluno), incluindo as recusadas. O notebook 03 simula um ciclo com as entradas do PEDE 2024 e
mostra volume, taxa de recusa, taxa de alerta, PSI de `inde`, distância e probabilidade contra a
referência 2022→24 e a qualidade quando o rótulo chega. Limites, ações e privacidade em
[`docs/monitoring_plan.md`](docs/monitoring_plan.md).

## Página de demonstração

A pasta `site/` tem uma página estática (HTML, CSS e JavaScript, sem build) para mostrar o
projeto fora da Databricks: um simulador da regra servida, a tabela de resultados com o quality
gate, o pipeline e as notas de uso responsável. A regra roda no navegador (`site/assets/regra.js`,
port de `src/serving.py` com os parâmetros do model card), então a página não chama o endpoint,
não precisa de token e não usa dado de aluno: os exemplos são sintéticos e as métricas são
agregadas. A probabilidade pode diferir do endpoint na terceira casa decimal, porque o model card
arredonda o intercepto e o coeficiente.

Para publicar na Vercel, importe o repositório sem mudar nada: o `vercel.json` da raiz não roda
instalação nem build e serve só a pasta `site/`. Para ver localmente:
`python -m http.server -d site 8000`. Nada no pipeline, nos notebooks, nos testes ou no CI
depende dessa pasta.

## Estrutura do repositório

```
passos-magicos-mlops/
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
│   ├── features.py           # pares t → t+1, alvo, features, guarda contra vazamento
│   ├── pipeline.py           # etapa de dados ponta a ponta (bronze, silver, gold, qualidade)
│   ├── train.py              # baselines, candidatos, protocolo de validação, log no MLflow
│   ├── evaluate.py           # métricas, threshold, calibração, erros e quality gate
│   ├── predict.py            # validação de entrada
│   ├── serving.py            # regra servida (pyfunc), registro no UC e deploy do endpoint
│   ├── client.py             # cliente do endpoint de Model Serving (mlflow ou REST)
│   └── monitoring.py         # log de previsões, PSI / drift e resumo operacional
├── tests/
│   ├── test_input_validation.py
│   ├── test_data_quality.py
│   ├── test_pede_data.py     # leitura e padronização da base (dados sintéticos)
│   ├── test_features_pairs.py  # pares, alvo e vazamento (dados sintéticos)
│   ├── test_quality_gate.py
│   ├── test_train.py         # treino, gate e MLflow (dados sintéticos)
│   ├── test_serving.py       # regra servida, assinatura, registro e endpoint (clientes falsos)
│   ├── test_monitoring.py    # log de previsões e drift
│   └── test_client.py
├── docs/
│   ├── architecture.md
│   ├── model_card.md
│   ├── monitoring_plan.md
│   └── entregaveis.txt       # modelo do TXT de entrega
├── models/                   # artefatos locais (ignorados pelo Git)
├── site/                     # página de demonstração estática (Vercel)
├── vercel.json               # serve só site/, sem instalar nem buildar nada
└── reports/figures/          # gráficos para relatório e apresentação
```

## Como reproduzir

### 1. Localmente (testes e desenvolvimento)

```bash
git clone https://github.com/Wanderluzter/passos-magicos-mlops.git
cd passos-magicos-mlops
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
3. Rode a primeira célula do notebook 01: ela cria o Volume `workspace.default.raw`.
   Depois, em **Catalog > workspace > default > Volumes > raw**, use **Upload to this
   volume** e envie `BASE DE DADOS PEDE - DATATHON.xlsx` com esse nome.
4. Rode os notebooks em ordem:
   1. `01_data_quality_and_features`: ingestão em Delta, qualidade e features.
   2. `02_train_and_evaluate`: baselines, candidatos, MLflow e quality gate (lê
      `pede_features`; rode depois do 01).
   3. `03_register_and_inference`: registro no Unity Catalog, deploy no Model Serving,
      inferência válida e inválida, log de previsões e drift (rode depois do 02; a primeira
      subida do endpoint leva de 10 a 20 minutos).
5. Para consumir o endpoint de fora do workspace, copie `.env.example` para `.env`,
   preencha localmente, carregue com `set -a; source .env; set +a` e rode
   `python -m src.client --inde 6.15 --fase 2`.

## Requisitos obrigatórios

| # | Requisito | Onde está | Status |
|---|---|---|---|
| 1 | Definição do problema e do alvo | `docs/model_card.md`, notebook 01 | ✅ |
| 2 | Qualidade e preparação dos dados | `src/data.py`, `src/features.py`, notebook 01 | ✅ |
| 3 | Baseline e comparação de modelos | `src/train.py`, `src/evaluate.py`, notebook 02 | ✅ (falta rodar na Databricks) |
| 4 | Experimentos com MLflow | `src/train.py`, notebook 02 | ✅ (falta rodar na Databricks) |
| 5 | Registro e versionamento | `src/serving.py`, notebook 03 | ✅ código (falta rodar na Databricks) |
| 6 | Quality gate | `configs/config.yaml`, `src/evaluate.py`, notebook 02 | ✅ critérios e resultado (reprovado nas duas rodadas) |
| 7 | Deploy e inferência (com entrada inválida) | `src/serving.py`, `src/predict.py`, notebook 03, testes | ✅ código (falta rodar na Databricks) |
| 8 | Consumo demonstrável | `src/client.py`, notebook 03 | ✅ código (falta rodar na Databricks) |
| 9 | Monitoramento e governança | `src/monitoring.py`, `docs/monitoring_plan.md`, notebook 03 | ✅ código e plano (falta rodar na Databricks) |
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
| Model Serving | Sim (Small, scale to zero) | Endpoint `passos_magicos_endpoint` com a versão `champion` |
| Jobs agendados | A VERIFICAR | |

### Deploy e consumo

O deploy principal é o endpoint de **Model Serving** (detalhes em
[Registro, deploy e consumo](#registro-deploy-e-consumo)). URL de inferência:

```
https://<DATABRICKS_HOST>/serving-endpoints/passos_magicos_endpoint/invocations
```

O nome do endpoint fica em `configs/config.yaml` (`serving.endpoint_name`) ou em
`SERVING_ENDPOINT_NAME`. Se o workspace recusar mais um endpoint, apague endpoints de teste em
**Serving**.

**Plano B:** se o endpoint ficar indisponível, o notebook 03 traz a inferência em lote com o
modelo carregado do registro (`models:/workspace.default.modelo_passos_magicos@champion`). Nesse
caso a entrega registra que não houve deploy em endpoint.

## Segurança e privacidade

- Nenhum token, senha ou credencial no código ou nos notebooks: use Databricks Secrets ou
  variáveis de ambiente (veja `.env.example`).
- Nenhum dado de estudante no repositório: `data/` só guarda `.gitkeep`.
- Exemplos de inferência usam dados sintéticos.
- Identificadores diretos nunca são usados como feature.
