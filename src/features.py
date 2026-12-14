"""Pares aluno-ano, alvo e tabela de features (Requisitos 1 e 2), sem vazamento.

Alvo: **queda de Pedra no ciclo PEDE seguinte**. Para cada aluno avaliado nos anos t e
t+1, ``queda_pedra = 1`` se a Pedra em t+1 for inferior à Pedra em t (Quartzo < Ágata <
Ametista < Topázio, cortes de INDE 6, 7 e 8). Quem já está em Quartzo em t fica fora da
população (não tem como cair), assim como a Casa Mágica (fase 11), cujo INDE usa outra
fórmula.

Momento da previsão: logo após o fechamento do PEDE do ano t. Por isso todas as features
vêm do ano t ou de anos anteriores; nada do ano t+1 entra como feature.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "queda_pedra"
KEY_COLUMNS = ["ra", "ano"]
# colunas do ano t+1 que ficam na tabela só para auditoria e análise de erros
AUDIT_COLUMNS = ["inde_t1", "pedra_ord_t1"]


class LeakageError(ValueError):
    """Uma coluna proibida (alvo, identificador ou dado futuro) foi usada como feature."""


def assert_no_leakage(feature_columns: Iterable[str], forbidden: Iterable[str]) -> None:
    """Falha se alguma feature estiver na lista de colunas proibidas."""
    leaked = sorted(set(feature_columns) & set(forbidden))
    if leaked:
        raise LeakageError(f"Colunas proibidas usadas como feature: {leaked}")


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Pré-processamento padrão: imputação + escala (numéricas) e one-hot (categóricas).

    O pré-processador é ajustado só no treino, dentro do Pipeline do modelo, para não
    vazar estatísticas da validação ou do teste.
    """
    numeric_pipe = Pipeline(
        [
            # keep_empty_features: coluna toda nula no treino (ipp em 2022) vira 0 e fica com
            # peso zero, em vez de sumir e mudar o número de colunas.
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)]
    )


# ---------------------------------------------------------------------------
# Features derivadas (só do ano t ou antes)
# ---------------------------------------------------------------------------


def lower_cut_distance(inde: pd.Series, cuts: list[float]) -> pd.Series:
    """Distância do INDE ao corte inferior da Pedra atual (NaN para Quartzo ou sem INDE).

    Ex.: com cortes 6/7/8, INDE 7,3 (Ametista) -> 0,3. Também é o baseline do quality gate:
    quanto menor a distância, maior o risco de cair de faixa.
    """
    cuts_arr = np.asarray(sorted(cuts), dtype=float)
    values = inde.to_numpy(dtype=float)
    idx = np.searchsorted(cuts_arr, values, side="right") - 1
    lower = np.where(idx >= 0, cuts_arr[np.clip(idx, 0, None)], np.nan)
    out = values - lower
    out[np.isnan(values)] = np.nan
    return pd.Series(out, index=inde.index, dtype=float)


def add_derived_features(df: pd.DataFrame, cuts: list[float]) -> pd.DataFrame:
    """Acrescenta as features derivadas do ano t."""
    out = df.copy()
    out["dist_corte_inferior"] = lower_cut_distance(out["inde"], cuts)
    out["delta_inde"] = out["inde"] - out["inde_anterior"]
    out["defasagem_negativa"] = (out["defasagem"] < 0).astype(float).where(out["defasagem"].notna())
    return out


# ---------------------------------------------------------------------------
# Rodada 2: features derivadas dentro do Pipeline do modelo
# ---------------------------------------------------------------------------

DERIVED_COMPONENTS = ("ida", "ieg", "ips", "ipv", "iaa", "ian")


class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Acrescenta features calculadas da própria linha (ano t), dentro do Pipeline.

    Ficam no Pipeline, e não na tabela gold, para o modelo implantado receber só as colunas
    brutas do PEDE do ano t e calcular o resto sozinho. Não aprende nada no ``fit``.

    - ``dist_corte_superior``: quanto falta para subir de Pedra (Topázio usa ``topo``).
    - ``posicao_faixa``: posição do INDE dentro da faixa da Pedra atual (0 = no corte de
      baixo, 1 = no corte de cima).
    - ``<indicador>_menos_inde``: diferença de cada indicador para o INDE do aluno. Indicador
      muito acima do INDE tende a puxar o INDE do ano seguinte para cima, e vice-versa.
    """

    def __init__(self, cuts=(6.0, 7.0, 8.0), topo=10.0, components=DERIVED_COMPONENTS):
        self.cuts = cuts
        self.topo = topo
        self.components = components

    def new_columns(self) -> list[str]:
        return ["dist_corte_superior", "posicao_faixa"] + [
            f"{c}_menos_inde" for c in self.components
        ]

    def fit(self, X: pd.DataFrame, y=None):
        missing = [c for c in ("inde", *self.components) if c not in X.columns]
        if missing:
            raise KeyError(f"Colunas necessárias para as features derivadas: {missing}")
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        inde = pd.to_numeric(out["inde"], errors="coerce").to_numpy(dtype=float)
        bounds = np.asarray(sorted(float(c) for c in self.cuts) + [float(self.topo)])
        idx = np.searchsorted(bounds[:-1], inde, side="right") - 1
        valid = (idx >= 0) & ~np.isnan(inde)
        safe = np.clip(idx, 0, len(bounds) - 2)
        lower = np.where(valid, bounds[safe], np.nan)
        upper = np.where(valid, bounds[safe + 1], np.nan)
        out["dist_corte_superior"] = upper - inde
        out["posicao_faixa"] = np.clip((inde - lower) / (upper - lower), 0.0, 1.0)
        for c in self.components:
            out[f"{c}_menos_inde"] = pd.to_numeric(out[c], errors="coerce").to_numpy(float) - inde
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + self.new_columns(), dtype=object)


# ---------------------------------------------------------------------------
# Pares t -> t+1 e alvo
# ---------------------------------------------------------------------------


def build_target(pairs: pd.DataFrame) -> pd.Series:
    """Alvo: 1 se a Pedra de t+1 for inferior à Pedra de t, 0 caso contrário."""
    return (pairs["pedra_ord_t1"] < pairs["pedra_ord"]).astype(int).rename(TARGET)


def build_pairs(silver: pd.DataFrame, year_t: int, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """Pares (aluno, t) com features de t, o resultado de t+1 e o alvo, já na população.

    População: INDE preenchido em t e t+1, fora de Quartzo em t e fora da Casa Mágica
    (fase >= ``casa_magica_fase``) em t e em t+1.
    """
    cuts = [float(c) for c in data_cfg["pedra_cuts"]]
    casa = float(data_cfg.get("casa_magica_fase", 11))
    t = silver[silver["ano"] == year_t].copy()
    t1 = silver[silver["ano"] == year_t + 1][["ra_harmonizado", "inde", "pedra_ord", "fase"]]
    t1 = t1.rename(columns={"inde": "inde_t1", "pedra_ord": "pedra_ord_t1", "fase": "fase_t1"})
    pairs = t.merge(t1, on="ra_harmonizado", how="inner", validate="one_to_one")

    pop = (
        pairs["inde"].notna()
        & pairs["inde_t1"].notna()
        & (pairs["pedra_ord"] > 0)
        & ~(pairs["fase"] >= casa)
        & ~(pairs["fase_t1"] >= casa)
    )
    pairs = pairs[pop].copy()
    pairs = add_derived_features(pairs, cuts)
    pairs[TARGET] = build_target(pairs)
    pairs["par"] = f"{year_t}->{year_t + 1}"
    return pairs.reset_index(drop=True)


def pair_population_counts(silver: pd.DataFrame, year_t: int, data_cfg: dict) -> dict[str, int]:
    """Quantos alunos ficam em cada filtro da população (para documentar o funil)."""
    casa = float(data_cfg.get("casa_magica_fase", 11))
    t = silver[silver["ano"] == year_t]
    t1 = silver[silver["ano"] == year_t + 1][["ra_harmonizado", "inde", "fase"]]
    j = t.merge(t1, on="ra_harmonizado", suffixes=("", "_t1"))
    com_inde = j[j["inde"].notna() & j["inde_t1"].notna()]
    sem_casa = com_inde[~(com_inde["fase"] >= casa) & ~(com_inde["fase_t1"] >= casa)]
    return {
        "alunos_em_t": int(len(t)),
        "presentes_em_t_e_t1": int(len(j)),
        "com_inde_nos_dois_anos": int(len(com_inde)),
        "sem_casa_magica": int(len(sem_casa)),
        "populacao_sem_quartzo": int((sem_casa["pedra_ord"] > 0).sum()),
    }


def feature_columns(cfg: dict[str, Any]) -> list[str]:
    """Features do modelo, na ordem do config (numéricas e depois categóricas)."""
    return list(cfg["features"]["numeric"]) + list(cfg["features"]["categorical"])


def build_feature_table(silver: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Tabela gold: um par aluno-ano por linha, com split, features, auditoria e alvo.

    ``ra`` é o RA harmonizado (mesmo aluno em todos os anos), usado só como grupo na
    validação cruzada; ``ano`` é o ano t da previsão.
    """
    data_cfg = cfg["data"]
    features = feature_columns(cfg)
    fairness = list(cfg["features"].get("fairness", []))
    assert_no_leakage(features, cfg["features"]["forbidden"])

    parts = []
    for spec in data_cfg["pairs"]:
        pairs = build_pairs(silver, int(spec["t"]), data_cfg)
        pairs["split"] = spec["split"]
        parts.append(pairs)
    pairs = pd.concat(parts, ignore_index=True)
    pairs["ra"] = pairs["ra_harmonizado"]

    cols = KEY_COLUMNS + ["par", "split"] + features
    cols += [c for c in fairness if c not in cols] + AUDIT_COLUMNS + [TARGET]
    missing = [c for c in cols if c not in pairs.columns]
    if missing:
        raise KeyError(f"Colunas do config ausentes nos pares: {missing}")
    gold = pairs[cols].copy()
    gold["ano"] = gold["ano"].astype("int64")
    gold[TARGET] = gold[TARGET].astype("int64")
    return gold


def target_by_split(gold: pd.DataFrame) -> pd.DataFrame:
    """Distribuição do alvo por par e split (n, positivos, taxa)."""
    g = gold.groupby(["par", "split"])[TARGET].agg(n="count", positivos="sum", taxa="mean")
    g["taxa"] = g["taxa"].round(3)
    return g.reset_index()
