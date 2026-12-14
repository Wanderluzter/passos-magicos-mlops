# Arquitetura

> Atualizado em 14/12/2026 com o notebook 03 (registro, deploy e monitoramento).

## Fluxo

```
Base Passos Mágicos (arquivo original)
        │  upload para Volume do Unity Catalog
        ▼
[bronze] tabela Delta bruta ──► verificações de qualidade (src/data.py)
        │
        ▼
[silver] dados limpos (formato aluno-ano)
        │  src/features.py (sem vazamento)
        ▼
[gold]  tabela de features + alvo
        │
        ▼
Treino baseline + candidatos ──► MLflow (parâmetros, métricas, artefatos, commit)
        │
        ▼
Quality gate (critérios definidos antes) ──► candidatos REPROVADOS (rodadas 1 e 2)
        │ vence a referência: regra da distância ao corte (src/serving.py, pyfunc)
        ▼
Registro no Unity Catalog: workspace.default.modelo_passos_magicos
   - versão do gradient boosting: tag quality_gate=reprovado, sem alias
   - versão da regra: alias "champion", assinatura inde/fase -> probabilidade e sinal
        │
        ▼
Deploy: endpoint de Model Serving passos_magicos_endpoint (plano B: lote no notebook)
        │  validação de entrada no modelo (HTTP 400 com a lista de erros)
        ▼
Consumo: src/client.py / notebook 03 (mlflow.deployments ou REST com token)
        │
        ▼
Log de previsões (pede_predictions) ──► PSI, taxa de recusa e de alerta, qualidade no ciclo seguinte
```

## Componentes

| Etapa | Onde | Artefato |
|---|---|---|
| Ingestão | `notebooks/01_...` | `<catalog>.<schema>.pede_bronze` |
| Qualidade e features | `notebooks/01_...`, `src/data.py`, `src/features.py` | `pede_silver`, `pede_features` |
| Treino e avaliação | `notebooks/02_...`, `src/train.py`, `src/evaluate.py` | runs no experimento MLflow |
| Registro e deploy | `notebooks/03_...`, `src/serving.py` | `modelo_passos_magicos@champion`, endpoint `passos_magicos_endpoint` |
| Consumo | `src/client.py`, `src/predict.py` | probabilidade, sinal, Pedra, leitura e aviso |
| Monitoramento | `src/monitoring.py`, `docs/monitoring_plan.md` | `pede_predictions` |

## Decisões e limitações do ambiente

| Recurso | Disponível na Free Edition? | Decisão / alternativa |
|---|---|---|
| Unity Catalog | Sim | Catálogo `workspace`, schema `default` (configurável) |
| Model Registry (UC) | Sim (`databricks-uc`) | Versão servida com alias `champion`; reprovada sem alias |
| Model Serving | Sim (Small, scale to zero) | Deploy principal: endpoint REST `/serving-endpoints/passos_magicos_endpoint/invocations` |
| Inference tables (AI Gateway) | A VERIFICAR | Log próprio em `pede_predictions`, gravado pelo notebook/cliente |
| Jobs agendados | A VERIFICAR | |

Plano B, só se o endpoint ficar indisponível: inferência em lote com o modelo carregado do
registro (notebook 03), registrando que não houve deploy em endpoint.
