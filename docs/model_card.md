# Model card

> Preencher à medida que o projeto avança. Nada aqui deve ser inventado: o que ainda não
> foi decidido fica marcado como **A DEFINIR**.

## Identificação
- **Nome no registro:** `workspace.default.modelo_passos_magicos` (config); nenhuma versão
  registrada ainda.
- **Versão aprovada:** nenhuma. Na execução de 14/12/2026 o candidato foi **reprovado** no
  quality gate (ver "Avaliação").
- **Run do MLflow de origem:** run `teste_<campeão>` com a tag `papel=campeao` no experimento
  `/Shared/passos-magicos-mlops` (`src.train.find_champion_run` devolve o mais recente).
- **Commit do código:** tag `git_commit` de cada run; o gate foi fixado no commit `f5f321d`,
  antes do treino.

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
- **Candidatos:** regressão logística com todas as features (C escolhido no CV) e gradient
  boosting raso (HistGradientBoosting, profundidade 2 ou 3). Campeão = maior PR-AUC na
  validação: **gradient boosting** (profundidade 3, 300 iterações, taxa 0,05).
- **Threshold:** maior valor com recall ≥ 0,70 na validação (0,157 no campeão), fixo no
  teste. Falso negativo = aluno que vai cair fica sem acompanhamento (erro mais caro); falso
  positivo = atenção extra sem necessidade (custo de tempo da equipe e risco de rótulo).

Resultados com a base completa (execução local de 14/12/2026, mesmo código do notebook 02):

| Etapa | Modelo | ROC-AUC | PR-AUC | Recall | Precisão | Alunos sinalizados | Brier skill |
|---|---|---|---|---|---|---|---|
| Validação 2023→24 | baseline INDE | 0,510 | 0,279 | 0,70 | 0,28 | 69% | -0,015 |
| Validação 2023→24 | baseline distância ao corte | **0,661** | **0,405** | 0,70 | 0,36 | 54% | 0,062 |
| Validação 2023→24 | regressão logística | 0,628 | 0,334 | 0,70 | 0,36 | 54% | 0,027 |
| Validação 2023→24 | gradient boosting (campeão) | 0,604 | 0,366 | 0,70 | 0,33 | 60% | -0,062 |
| Teste 2024→25 | baseline INDE | 0,418 | 0,285 | 0,81 | 0,34 | 82% | -0,015 |
| Teste 2024→25 | baseline distância ao corte | 0,652 | 0,485 | 0,64 | 0,44 | 50% | 0,055 |
| Teste 2024→25 | gradient boosting (campeão) | **0,673** | **0,527** | 0,73 | 0,44 | 57% | 0,047 |

- **Quality gate (critérios em `configs/config.yaml`, fixados antes do treino):** PR-AUC ≥
  melhor baseline + 0,01, ROC-AUC ≥ melhor baseline, recall ≥ 0,60 e Brier skill ≥ 0, na
  validação **e** no teste.
- **Resultado: REPROVADO.** No teste o campeão passa em tudo (PR-AUC +0,042 sobre a distância
  ao corte). Na validação perde da distância ao corte em PR-AUC (0,366 contra 0,405) e ROC-AUC
  (0,604 contra 0,661) e tem Brier skill negativo. Pela regra definida antes, o candidato não
  pode ser promovido.
- **Versão das bibliotecas:** os números acima saíram do scikit-learn 1.10. Com o 1.5.2 o
  gradient boosting fica um pouco diferente (validação PR-AUC 0,376, teste 0,510), e o gate
  continua reprovado. As versões usadas ficam registradas como parâmetros no run do MLflow.
- **Leitura:** com só 522 pares de treino (2022→23, sem IPP e sem histórico do ano anterior),
  nenhum candidato supera a regra simples da distância ao corte. Com 2022→24 no treino, o
  gradient boosting passa a ganhar dela no teste. O ganho existe, mas não foi demonstrado nas
  duas janelas, que era a exigência.
- **Análise de erros (teste, campeão):** o modelo erra mais longe do corte (distância de 0,5 a
  1,0: recall 0,55) e acerta mais perto dele (abaixo de 0,25: recall 0,87). Na validação, a
  fase 3 a 5 recebe muitos alertas (73%) para uma taxa real de 15%. Recall parecido entre
  meninas (0,71) e meninos (0,76). Escola privada tem taxa de queda bem menor (13% contra 37%).
- **Calibração:** no teste o modelo subestima o risco nas faixas baixas (a taxa de queda subiu
  de 27,5% para 34,4%); na validação superestima nas faixas altas.
- **Importância (permutação na validação):** distância ao corte, IAA, idade, IPV e INDE.

## Assinatura (entrada e saída)
- **Entrada:** ver `input_schema` em `configs/config.yaml` (a confirmar com o dicionário).
- **Saída:** `score` (0 a 1), `sinal_de_atencao` (bool), `threshold`, `aviso`.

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
