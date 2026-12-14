# Model card

> Preencher à medida que o projeto avança. Nada aqui deve ser inventado: o que ainda não
> foi decidido fica marcado como **A DEFINIR**.

## Identificação
- **Nome no registro:** A DEFINIR (ex.: `workspace.passos_magicos.modelo_passos_magicos`)
- **Versão aprovada:** A DEFINIR
- **Run do MLflow de origem:** A DEFINIR
- **Commit do código:** A DEFINIR

## Problema (Requisito 1)
- **Objetivo:** A DEFINIR
- **Variável-alvo e definição operacional:** A DEFINIR
- **População:** A DEFINIR
- **Unidade de análise:** A DEFINIR (ex.: aluno-ano)
- **Momento da previsão:** A DEFINIR
- **Hipótese de uso:** apoiar a equipe pedagógica a priorizar quem talvez precise de
  acompanhamento adicional. A previsão é um sinal, não uma decisão.

## Dados
- **Fonte:** base do case Passos Mágicos (repositório oficial da FIAP).
- **Período:** A DEFINIR
- **Features usadas:** A DEFINIR
- **Colunas excluídas e motivo:** identificadores diretos; variáveis posteriores ao momento
  da previsão; indicadores compostos que contêm o alvo (A REVISAR).

## Avaliação (Requisitos 3 e 6)
- **Estratégia de validação:** A DEFINIR (temporal ou por aluno)
- **Métrica principal e justificativa:** A DEFINIR
- **Métricas complementares:** A DEFINIR
- **Baseline:** A DEFINIR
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
