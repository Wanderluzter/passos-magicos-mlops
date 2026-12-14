# Arquitetura

> Rascunho inicial. Atualizar com os recursos realmente disponíveis no workspace.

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
Quality gate (critérios definidos antes) ──► rejeita ou aprova
        │ aprovado
        ▼
Registro no Unity Catalog (nome, versão, assinatura, alias "champion")
        │
        ▼
Deploy: endpoint de Model Serving (plano B: inferência em lote)
        │
        ▼
Consumo: src/client.py / notebook 03  ──► log de previsões ──► monitoramento
```

## Componentes

| Etapa | Onde | Artefato |
|---|---|---|
| Ingestão | `notebooks/01_...` | `<catalog>.<schema>.pede_bronze` |
| Qualidade e features | `notebooks/01_...`, `src/data.py`, `src/features.py` | `pede_silver`, `pede_features` |
| Treino e avaliação | `notebooks/02_...`, `src/train.py`, `src/evaluate.py` | runs no experimento MLflow |
| Registro e deploy | `notebooks/03_...` | modelo no UC, endpoint (se houver) |
| Consumo | `src/client.py`, `src/predict.py` | resposta com score + aviso |
| Monitoramento | `src/monitoring.py`, `docs/monitoring_plan.md` | `pede_predictions` |

## Decisões e limitações do ambiente

| Recurso | Disponível na Free Edition? | Decisão / alternativa |
|---|---|---|
| Unity Catalog | Sim | Catálogo `workspace`, schema `default` (configurável) |
| Model Registry (UC) | Sim (`databricks-uc`) | Versão aprovada com alias `champion` |
| Model Serving | Sim (Small, scale to zero) | Deploy principal: endpoint REST `/serving-endpoints/<endpoint>/invocations` |
| Jobs agendados | A VERIFICAR | |

Plano B, só se o endpoint ficar indisponível: inferência em lote com o modelo carregado do
registro (notebook 03), registrando que não houve deploy em endpoint.
