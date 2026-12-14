# Dados

Esta pasta existe só para organização local. **Nenhum dado de aluno é versionado** (veja `.gitignore`).

| Pasta | Conteúdo |
|---|---|
| `raw/` | Base original da Passos Mágicos, como baixada. Nunca editar. |
| `interim/` | Dados intermediários (limpeza, junções). |
| `processed/` | Tabela final de features usada no treino. |
| `external/` | Dicionário de dados e outras fontes de apoio. |

## Origem

Base oficial do case: https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon

Arquivo usado: `BASE DE DADOS PEDE - DATATHON.xlsx` (abas PEDE2022 a PEDE2025).

No Databricks, o arquivo vai para o Volume `workspace.default.raw` e o notebook 01 grava as
tabelas Delta `pede_bronze`, `pede_silver`, `pede_features` (gold) e `pede_qualidade`
(veja `configs/config.yaml`). Para rodar localmente, coloque o arquivo em `data/raw/` e rode
`python -m src.pipeline "data/raw/BASE DE DADOS PEDE - DATATHON.xlsx"`.
