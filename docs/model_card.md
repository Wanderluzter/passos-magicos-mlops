# Model card

> Atualizado em 14/12/2026 com o registro e o deploy (notebook 03).

## Identificação
- **Nome no registro:** `workspace.default.modelo_passos_magicos` (Unity Catalog).
- **Versão servida (alias `champion`):** a **regra da distância ao corte**, registrada pelo
  notebook 03 a partir do run `03_regra_dist_corte_servida` (tags `papel=servido`,
  `quality_gate=referencia_vencedora`). É a versão no endpoint `passos_magicos_endpoint`.
- **Versão reprovada, só para rastreabilidade:** o campeão do notebook 02 (gradient boosting com
  features derivadas), registrado no mesmo modelo **sem alias**, com as tags
  `quality_gate=reprovado`, `papel=candidato_reprovado` e a justificativa na descrição.
- **Runs de origem:** experimento `/Shared/passos-magicos-mlops`. O run pai
  `02_treino_e_avaliacao` tem o gate (tag `quality_gate`, artefato
  `quality_gate_resultado.json`); o run da regra tem a tag `origem_gate_run_id` apontando para
  ele. Os números de versão saem na execução do notebook 03 no workspace.
- **Commit do código:** tag `git_commit` de cada run e de cada versão registrada; o gate foi
  fixado no commit `f5f321d`, antes do treino.

## Por que a regra é a versão promovida
O gate exige que o candidato vença os dois baselines na validação **e** no teste. Nenhum
candidato venceu a distância ao corte na validação 2023→24 (rodadas 1 e 2), então nenhum modelo
treinado pode ser promovido, e o protocolo não permite uma terceira rodada sobre o mesmo teste.
A versão servida é a própria referência que venceu: uma regressão logística de uma variável sobre
a distância do INDE ao corte inferior da Pedra atual, ajustada como no `baseline_dist_corte` do
notebook 02 (threshold escolhido na validação, coeficientes reajustados em 2022→24).

| Parâmetro | Valor (base completa, execução local de 14/12/2026) |
|---|---|
| Intercepto | -0,077 |
| Coeficiente da distância ao corte | -1,877 |
| Threshold (recall ≥ 0,70 na validação) | 0,245 |
| Distância em que o sinal acende | abaixo de 0,56 ponto de INDE do corte de baixo |
| Validação 2023→24 | PR-AUC 0,405 · ROC-AUC 0,661 · recall 0,70 · 54% sinalizados |
| Teste 2024→25 | PR-AUC 0,485 · ROC-AUC 0,652 · recall 0,64 · 50% sinalizados |

## Problema (Requisito 1)
- **Objetivo:** apontar, logo após o fechamento do PEDE, quais alunos têm mais chance de cair
  de Pedra no ano seguinte.
- **Variável-alvo e definição operacional:** `queda_pedra = 1` se a Pedra em t+1 for inferior
  à Pedra em t (Quartzo < Ágata < Ametista < Topázio), com a Pedra recalculada pelo INDE nos
  cortes 6, 7 e 8 (os cortes observados nos dados de 2022 a 2025).
- **População:** alunos com INDE em t e t+1, fora de Quartzo em t (não têm como cair) e fora
  da Casa Mágica (fase 11, INDE com outra fórmula).
- **Unidade de análise:** par aluno-ano (t → t+1).
- **Momento da previsão:** fechamento do PEDE do ano t, no planejamento do ano letivo t+1.
- **Hipótese de uso:** apoiar a equipe pedagógica a priorizar quem talvez precise de
  acompanhamento preventivo. A previsão é um sinal, não uma decisão.

## Dados
- **Fonte:** `BASE DE DADOS PEDE - DATATHON.xlsx` (repositório oficial da FIAP, abas
  PEDE2022 a PEDE2025).
- **Período:** pares 2022→23 (treino, 522), 2023→24 (validação, 636) e 2024→25 (teste, 657).
- **Features usadas:** lista em `features.numeric` e `features.categorical` de
  `configs/config.yaml` (INDE, Pedra, distância ao corte inferior, histórico do ano anterior,
  indicadores IAN, IDA, IEG, IAA, IPS, IPV, IPP, notas, defasagem, fase, idade, anos na
  Passos Mágicos, tipo de instituição). Gênero só para análise de viés.
- **Colunas excluídas e motivo:** tudo do ano t+1 (vazamento); RA, nome, data de nascimento,
  avaliadores, escola e turma (identificação); Atingiu PV, Indicado, recomendações e
  destaques (só preenchidos em 2022); Inglês (mais de 60% nulo).
- **Qualidade:** relatório completo na tabela `pede_qualidade` (notebook 01).

## Avaliação (Requisitos 3 e 6)
- **Estratégia de validação:** temporal. Hiperparâmetros escolhidos por GroupKFold por aluno
  (`ra`, 5 dobras) dentro do treino 2022→23; comparação e escolha na validação 2023→24;
  confirmação única no teste 2024→25 com o campeão retreinado em 2022→24.
- **Métrica principal:** PR-AUC. A classe positiva é minoria (27% a 34%) e o uso é ordenar
  alunos por risco para priorizar acompanhamento; a PR-AUC mede justamente a qualidade da
  lista no topo, onde a ROC-AUC é otimista com classes desbalanceadas.
- **Métricas complementares:** ROC-AUC (ordenação geral), recall e precisão no threshold (o
  que a equipe vê), taxa de alerta (carga de trabalho), Brier e Brier skill (qualidade da
  probabilidade), calibração por faixa.
- **Baselines:** regressão logística de uma variável com o INDE de t e com a distância do INDE
  ao corte inferior da Pedra atual.
- **Candidatos, rodada 1:** regressão logística com todas as features (C escolhido no CV) e
  gradient boosting raso (HistGradientBoosting, profundidade 2 ou 3).
- **Candidatos, rodada 2** (registrados no config no commit `dca6181`, antes de rodar, com o
  mesmo gate): os mesmos dois modelos com features derivadas calculadas dentro do Pipeline
  (distância ao corte de cima, posição do INDE na faixa da Pedra, cada indicador menos o
  INDE) e um gradient boosting com restrição monotônica (o risco nunca sobe quando o aluno se
  afasta do corte de baixo). Os candidatos da rodada 1 continuam na disputa.
- **Campeão** (maior PR-AUC na validação entre todos os candidatos): **gradient boosting com
  features derivadas** (profundidade 3, 100 iterações, taxa 0,05, folhas com 20 ou mais).
- **Threshold:** maior valor com recall ≥ 0,70 na validação (0,205 no campeão), fixo no
  teste. Falso negativo = aluno que vai cair fica sem acompanhamento (erro mais caro); falso
  positivo = atenção extra sem necessidade (custo de tempo da equipe e risco de rótulo).

Resultados com a base completa (execução local de 14/12/2026, scikit-learn 1.10, mesmo código
do notebook 02):

| Etapa | Modelo | ROC-AUC | PR-AUC | Recall | Precisão | Alunos sinalizados | Brier skill |
|---|---|---|---|---|---|---|---|
| Validação 2023→24 | baseline INDE | 0,510 | 0,279 | 0,70 | 0,28 | 69% | -0,015 |
| Validação 2023→24 | baseline distância ao corte | **0,661** | **0,405** | 0,70 | 0,36 | 54% | 0,062 |
| Validação 2023→24 | regressão logística | 0,628 | 0,334 | 0,70 | 0,36 | 54% | 0,027 |
| Validação 2023→24 | gradient boosting | 0,604 | 0,366 | 0,70 | 0,33 | 60% | -0,062 |
| Validação 2023→24 | regressão logística + derivadas | 0,647 | 0,349 | 0,70 | 0,38 | 51% | 0,038 |
| Validação 2023→24 | gradient boosting + derivadas (campeão) | 0,640 | 0,386 | 0,70 | 0,34 | 58% | 0,029 |
| Validação 2023→24 | gradient boosting monotônico | 0,645 | 0,376 | 0,70 | 0,34 | 56% | 0,017 |
| Teste 2024→25 | baseline INDE | 0,418 | 0,285 | 0,81 | 0,34 | 82% | -0,015 |
| Teste 2024→25 | baseline distância ao corte | 0,652 | 0,485 | 0,64 | 0,44 | 50% | 0,055 |
| Teste 2024→25 | gradient boosting + derivadas (campeão) | **0,676** | **0,520** | 0,75 | 0,45 | 58% | 0,077 |

- **Quality gate (critérios em `configs/config.yaml`, fixados antes do treino e iguais nas duas
  rodadas):** PR-AUC ≥ melhor baseline + 0,01, ROC-AUC ≥ melhor baseline, recall ≥ 0,60 e
  Brier skill ≥ 0, na validação **e** no teste.
- **Resultado: REPROVADO nas duas rodadas.** Rodada 1: campeão gradient boosting, validação
  PR-AUC 0,366 contra 0,405 da distância ao corte (teste 0,527 contra 0,485). Rodada 2: as
  features derivadas melhoraram a validação (PR-AUC 0,386, ROC-AUC 0,640, Brier skill
  positivo), mas o campeão ainda perde da distância ao corte em PR-AUC e ROC-AUC na validação.
  No teste passa em tudo (PR-AUC +0,034).
- **Desvio de protocolo, registrado:** o teste 2024→25 já tinha sido visto na rodada 1, então
  o número de teste da rodada 2 pode ser otimista. Na rodada 2 o teste foi avaliado uma vez,
  só para o campeão escolhido na validação. O run do MLflow leva a tag `teste_ja_visto=true`.
  Não haverá rodada 3 sobre o mesmo teste.
- **Versão das bibliotecas:** com o scikit-learn 1.5.2 o campeão da rodada 2 muda para o
  gradient boosting monotônico (validação PR-AUC 0,395, teste 0,561), e o gate continua
  reprovado. As versões usadas ficam registradas como parâmetros no run do MLflow.
- **Leitura:** com só 522 pares de treino (2022→23, sem IPP e sem histórico do ano anterior),
  nenhum candidato supera a regra simples da distância ao corte na validação. Treinados com
  2022→24, os modelos ganham dela no teste. O ganho pode existir, mas não foi demonstrado nas
  duas janelas, que era a exigência. **Decisão: nenhum modelo treinado é promovido; a regra da
  distância ao corte é a versão servida** (ver "Por que a regra é a versão promovida").
- **Análise de erros (teste, campeão da rodada 2):** o modelo erra mais longe do corte
  (distância de 0,5 a 1,0: recall 0,52) e acerta mais perto dele (abaixo de 0,25: recall
  0,95). Na fase 3 a 5, 52% dos alunos são sinalizados para uma taxa real de 16%. Recall
  parecido entre meninas (0,73) e meninos (0,78). Escola privada tem taxa de queda bem menor
  (13% contra 37%).
- **Calibração:** no teste o modelo subestima o risco nas faixas de score abaixo de 0,3 (a taxa
  de queda subiu de 27,5% para 34,4%); na validação superestima na faixa mais alta.
- **Importância (permutação na validação, colunas de entrada):** INDE, IEG, idade, IAA e IPV.

## Assinatura (entrada e saída)
- **Entrada** (`input_schema` do config e assinatura no MLflow): `inde` (double, 0 a 10,
  obrigatório) e `fase` (long, 0 a 10, obrigatório) do ano t. A Pedra atual e a distância ao
  corte são calculadas dentro do modelo.
- **Recusas com HTTP 400 e a lista de erros:** campo ausente, nulo, a mais (ex.: nome), tipo
  errado, fora da faixa, INDE de Quartzo (não há Pedra inferior) e fase 11 (Casa Mágica).
- **Saída** (um objeto por registro): `pedra_atual`, `dist_corte_inferior`,
  `probabilidade_queda` (0 a 1), `sinal_de_atencao` (probabilidade ≥ threshold), `threshold`,
  `leitura` (texto curto), `modelo` e `aviso` (sinal de apoio, não decisão).
- Exemplo (aluno sintético): `{"inde": 6.15, "fase": 2}` → Ágata, 0,15 acima do corte,
  probabilidade 0,41, sinal aceso.

## Uso responsável
- Não usar a previsão isoladamente para decidir sobre um estudante.
- Comunicar a incerteza (score, não rótulo) junto com o aviso de uso.
- Correlação não implica causalidade.
- Vieses possíveis: o recall por gênero é parecido (0,71 e 0,76 no teste), mas escola pública
  e fases iniciais concentram as quedas; grupos com menos de 20 alunos não sustentam conclusão.

## Limitações
- Treino da primeira janela pequeno (522 pares) e sem IPP e histórico do ano anterior (2022).
- Taxa de queda maior em 2024→25 (34,4%) e fases reestruturadas em 2025: drift de rótulo e de
  features; a calibração piora no teste.
- Sobrevivência: só entram alunos avaliados em dois anos seguidos.
- Regressão à média perto do corte: a distância ao corte explica boa parte do sinal.
- A regra servida só usa a posição do INDE na faixa: não vê os indicadores nem o histórico do
  aluno, e depende dos cortes 6, 7 e 8. Uma mudança nos cortes ou na fórmula do INDE exige
  reajuste (ver `docs/monitoring_plan.md`).
