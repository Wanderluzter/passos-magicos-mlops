# Model card

> Preencher à medida que o projeto avança. Nada aqui deve ser inventado: o que ainda não
> foi decidido fica marcado como **A DEFINIR**.

## Identificação
- **Nome no registro:** A DEFINIR (ex.: `workspace.passos_magicos.modelo_passos_magicos`)
- **Versão aprovada:** A DEFINIR
- **Run do MLflow de origem:** A DEFINIR
- **Commit do código:** A DEFINIR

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
- **Estratégia de validação:** temporal (treino 2022→23, validação 2023→24, teste 2024→25),
  com GroupKFold por aluno (`ra`) dentro do treino
- **Métrica principal e justificativa:** A DEFINIR
- **Métricas complementares:** A DEFINIR
- **Baseline:** INDE de t e distância do INDE ao corte inferior da Pedra atual
- **Resultado do candidato:** A DEFINIR
- **Quality gate:** critérios em `configs/config.yaml`; resultado A DEFINIR
- **Threshold e impacto de falsos positivos e negativos:** A DEFINIR

## Assinatura (entrada e saída)
- **Entrada:** ver `input_schema` em `configs/config.yaml` (a confirmar com o dicionário).
- **Saída:** `score` (0 a 1), `sinal_de_atencao` (bool), `threshold`, `aviso`.

## Uso responsável
- Não usar a previsão isoladamente para decidir sobre um estudante.
- Comunicar a incerteza (score, não rótulo) junto com o aviso de uso.
- Correlação não implica causalidade.
- Vieses possíveis: A DEFINIR após a análise de segmentos.

## Limitações
- A DEFINIR
