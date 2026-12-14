# Plano de monitoramento e governança (Requisito 9)

## O que registrar a cada previsão
Tabela `pede_predictions`: features de entrada (sem identificadores diretos), score,
decisão no threshold, versão do modelo, id da requisição, data e hora, status
(sucesso ou erro de validação).

## Métricas operacionais
- Volume de requisições e taxa de erros de validação.
- Latência (se houver endpoint).
- Disponibilidade do endpoint ou sucesso dos jobs de inferência.

## Qualidade dos dados de entrada
- Mesmas checagens do `src/data.py` (nulos, faixas, tipos) aplicadas em produção.
- Alerta se a taxa de entradas inválidas passar de A DEFINIR.

## Drift
- PSI por feature contra a distribuição de treino (`src/monitoring.py`).
  - < 0.1 estável · 0.1 a 0.2 atenção · > 0.2 alerta e reavaliação.
- Mudança na distribuição dos scores e na proporção de sinais de atenção.

## Qualidade do modelo
- Quando o alvo real ficar observável (ex.: no ciclo de avaliação seguinte), recalcular a
  métrica principal e comparar com o valor aprovado no quality gate.
- Gatilho de retreino: A DEFINIR.

## Segurança e privacidade
- Credenciais só em Databricks Secrets ou variáveis de ambiente; nunca no Git.
- Nenhum dado pessoal identificável no repositório, nos logs ou nos exemplos.
- Acesso às tabelas restrito ao grupo do projeto.

## Limites de uso
- A previsão é sinal de apoio à investigação pedagógica, não rótulo definitivo.
- Revisão humana obrigatória antes de qualquer ação sobre um estudante.
