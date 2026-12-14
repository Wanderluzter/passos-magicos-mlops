# Plano de monitoramento e governança (Requisito 9)

O que está em produção: a regra da distância ao corte (`workspace.default.modelo_passos_magicos`,
alias `champion`), servida no endpoint `passos_magicos_endpoint`. Entrada: `inde` e `fase` do
aluno no fechamento do PEDE do ano t. Saída: probabilidade de queda de Pedra no ano seguinte,
sinal de atenção (probabilidade ≥ threshold), Pedra atual, distância ao corte, uma leitura em
texto e o aviso de uso. Código: `src/serving.py`, `src/client.py`, `src/monitoring.py`;
demonstração no notebook 03, seções 6 a 10.

## Uso esperado e ritmo

A previsão é feita uma vez por ciclo, no fechamento do PEDE (uma chamada por turma ou lote).
Por isso o monitoramento é por ciclo, não por minuto: o volume é de centenas de registros por
ano, e o rótulo (Pedra do ano seguinte) só chega um ciclo depois.

## O que registrar a cada previsão

Tabela Delta `workspace.default.pede_predictions` (`src/monitoring.py::predictions_log` e
`log_predictions`), uma linha por registro enviado, aceito ou recusado:

| Coluna | Para quê |
|---|---|
| `request_id`, `scored_at` (UTC) | agrupar por chamada e por ciclo |
| `endpoint`, `model_name`, `model_version` | saber qual versão gerou cada previsão |
| `status` (`ok` ou `recusado`), `erro` | taxa de recusa e motivo |
| `inde`, `fase` | drift de entrada (só o esquema de entrada; nada mais é gravado) |
| `pedra_atual`, `dist_corte_inferior`, `probabilidade_queda`, `sinal_de_atencao`, `threshold` | drift de saída e taxa de alerta |

Nenhum identificador de aluno (RA, nome) é aceito pelo endpoint nem gravado no log: um campo a
mais na entrada é recusado, e o log só guarda as colunas acima. Para medir qualidade quando o
rótulo chega, a escola liga o log aos alunos fora do endpoint, pela ordem do lote que ela mesma
enviou (é o que o notebook 03 faz com o PEDE 2024).

Alternativa nativa: se o workspace permitir, ativar as *inference tables* do AI Gateway no
endpoint, que gravam requisição e resposta automaticamente. A tabela própria continua útil por
ter as colunas já separadas e as recusas do cliente.

## Métricas e limites

| Tipo | Métrica | Limite | Ação |
|---|---|---|---|
| Operacional | disponibilidade do endpoint (estado READY em *Serving*) | falha na janela do ciclo | usar o plano B (lote no notebook 03) e registrar |
| Operacional | latência da chamada (aba *Metrics* do endpoint) | acima de 5 s por lote de 50 | verificar cold start do scale to zero; aquecer antes do ciclo |
| Operacional | taxa de recusa (`status = 'recusado'`) | acima de 5% dos registros | revisar a origem dos dados (planilha, formato do INDE, fase) |
| Entrada | PSI de `inde` e `dist_corte_inferior` contra 2022→24 | 0,1 atenção, 0,2 alerta (config `monitoring`) | atenção: anotar; alerta: reavaliar antes de usar o sinal |
| Entrada | fases fora do treino (ex.: reestruturação de fases de 2025) | qualquer ocorrência | revisar o escopo e o esquema |
| Saída | PSI de `probabilidade_queda`; taxa de alerta | taxa fora de 40% a 60% (foi 54% na validação, 50% no teste) | conferir mudança na fórmula do INDE ou nos cortes |
| Qualidade | PR-AUC e recall do ciclo, quando o rótulo chega | PR-AUC abaixo de 0,40 ou recall abaixo de 0,60 | reavaliar o threshold e a regra |

Referência de quando a regra foi registrada: PR-AUC 0,405 na validação 2023→24 e 0,485 no
teste 2024→25; recall 0,70 e 0,64 no threshold 0,245. No ensaio do notebook 03 com as entradas
do PEDE 2024, o PSI de `inde` ficou em 0,10 (atenção, INDE médio subiu de 7,51 para 7,71) e o
da distância ao corte e da probabilidade em 0,03 (estável).

## Quando reavaliar ou trocar o modelo

- **Mudança de regra do PEDE:** cortes de Pedra diferentes de 6, 7 e 8, nova fórmula de INDE ou
  reestruturação de fases. A regra depende diretamente dos cortes (`data.pedra_cuts`), então
  qualquer mudança exige reajustar e registrar nova versão.
- **Drift em alerta** (PSI ≥ 0,2) em `inde` ou na probabilidade.
- **Queda de qualidade** abaixo dos limites acima no ciclo em que o rótulo chega.
- **Novo ciclo fechado:** com um par a mais (2025→26), rodar de novo o notebook 02 com um teste
  novo e nunca visto. O gate do config continua valendo: um candidato só substitui a regra se
  vencer os baselines na validação e no teste. A troca é a mudança do alias `champion` no
  Unity Catalog; o endpoint segue o notebook 03 (seção 5).

## Segurança e privacidade

- Token e host só em variáveis de ambiente ou Databricks Secrets; nunca no Git nem no notebook.
  O `.gitignore` bloqueia `.env`, planilhas e o banco do MLflow.
- O repositório não tem dado de aluno: exemplos de entrada são sintéticos (`input_schema.example`)
  ou agregados (medianas).
- O log de previsões não tem identificador; o acesso às tabelas `pede_*` fica restrito ao grupo
  do projeto no Unity Catalog.
- O endpoint só aceita `inde` e `fase`; qualquer outro campo (por exemplo, nome) é recusado.

## Limites de uso

- O sinal é **apoio à investigação pedagógica**, não rótulo nem decisão sobre o estudante. A
  resposta traz esse aviso em toda previsão.
- Cerca de metade dos alunos recebe o sinal (threshold escolhido para recall 0,70): ele serve
  para priorizar conversas e acompanhamento, não para restringir oportunidades.
- A regra olha só a posição do INDE dentro da faixa. Não sabe nada do contexto do aluno; a
  equipe precisa combinar o sinal com o que conhece.
- Fora do escopo: alunos em Quartzo (não há Pedra inferior) e Casa Mágica (fase 11, outra
  fórmula de INDE). O endpoint recusa os dois com mensagem clara.
- Revisão humana antes de qualquer ação sobre um estudante.
