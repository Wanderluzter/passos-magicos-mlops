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

No Databricks, os dados vivem em tabelas Delta (veja `configs/config.yaml`), separadas em
camada bruta (`bronze`) e preparada (`silver`/`gold`). Para rodar localmente, baixe a base
e coloque os arquivos em `data/raw/`.
