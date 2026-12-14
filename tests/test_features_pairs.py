"""Pares t -> t+1, alvo de queda de Pedra e tabela gold (dados sintéticos)."""

import numpy as np
import pandas as pd
import pytest

from src.data import build_silver
from src.features import (
    AUDIT_COLUMNS,
    TARGET,
    LeakageError,
    build_feature_table,
    build_pairs,
    feature_columns,
    lower_cut_distance,
    pair_population_counts,
)
from src.pipeline import run_data_pipeline


@pytest.fixture
def silver(pede_sheets, data_cfg):
    return build_silver(pede_sheets, data_cfg)[0]


def test_lower_cut_distance():
    out = lower_cut_distance(pd.Series([5.5, 6.0, 7.3, 8.9, np.nan]), [6, 7, 8])
    assert np.isnan(out.iloc[0])  # Quartzo não tem corte inferior
    assert out.iloc[1:4].round(6).tolist() == [0.0, 0.3, 0.9]
    assert np.isnan(out.iloc[4])


def test_pairs_target_and_population(silver, data_cfg):
    pairs = build_pairs(silver, 2022, data_cfg).set_index("ra_harmonizado")
    # RA-3 (Quartzo) e RA-4 (sem INDE em 2023) ficam fora
    assert sorted(pairs.index) == ["RA-1", "RA-2"]
    assert pairs.loc["RA-1", TARGET] == 1  # Ametista -> Ágata
    assert pairs.loc["RA-2", TARGET] == 0  # Topázio -> Topázio


def test_pairs_features_come_from_year_t(silver, data_cfg):
    pairs = build_pairs(silver, 2022, data_cfg).set_index("ra_harmonizado")
    assert pairs.loc["RA-1", "inde"] == 7.5
    assert pairs.loc["RA-1", "inde_t1"] == 6.8
    assert pairs.loc["RA-1", "ano"] == 2022
    assert pairs.loc["RA-1", "dist_corte_inferior"] == pytest.approx(0.5)


def test_pairs_across_renumbered_year(silver, data_cfg):
    pairs = build_pairs(silver, 2024, data_cfg).set_index("ra_harmonizado")
    # RA-5 foi para a Casa Mágica e RA-6/RA-7 não têm ligação única
    assert sorted(pairs.index) == ["RA-1", "RA-2"]
    assert pairs.loc["RA-1", TARGET] == 1  # 7,1 -> 6,5
    assert pairs.loc["RA-2", TARGET] == 0  # sobe para Topázio


def test_population_funnel(silver, data_cfg):
    counts = pair_population_counts(silver, 2024, data_cfg)
    assert counts == {
        "alunos_em_t": 5,
        "presentes_em_t_e_t1": 3,
        "com_inde_nos_dois_anos": 3,
        "sem_casa_magica": 2,
        "populacao_sem_quartzo": 2,
    }


def test_feature_table_has_splits_and_no_future_columns(silver, full_cfg):
    gold = build_feature_table(silver, full_cfg)
    assert set(gold["split"]) == {"treino", "validacao", "teste"}
    assert gold.groupby("split").size().to_dict() == {"teste": 2, "treino": 2, "validacao": 3}
    feats = feature_columns(full_cfg)
    assert not set(feats) & set(full_cfg["features"]["forbidden"])
    assert not any(c.endswith("_t1") for c in feats)
    for col in AUDIT_COLUMNS + [TARGET]:
        assert col in full_cfg["features"]["forbidden"]
    assert not gold.duplicated(["ra", "ano"]).any()


def test_feature_table_rejects_forbidden_feature(silver, full_cfg):
    cfg = {
        **full_cfg,
        "features": {
            **full_cfg["features"],
            "numeric": full_cfg["features"]["numeric"] + ["inde_t1"],
        },
    }
    with pytest.raises(LeakageError):
        build_feature_table(silver, cfg)


def test_pipeline_end_to_end(pede_sheets, full_cfg):
    out = run_data_pipeline(pede_sheets, full_cfg)
    assert out.passed
    q = out.quality
    adj = q[(q["checagem"] == "ajustado_para_borda") & (q["coluna"] == "iaa")]
    assert adj["valor"].sum() == 1  # IAA 10,002 em 2024
    invalid = q[(q["checagem"] == "pedra_texto_invalido") & (q["escopo"] == "2024")]
    assert invalid["valor"].iloc[0] == 1  # INCLUIR
    alvo = q[(q["checagem"] == "alvo_positivos") & (q["escopo"] == "2022->2023")]
    assert alvo["valor"].iloc[0] == 1
    assert set(out.bronze["ano"]) == {2022, 2023, 2024, 2025}
    assert len(out.ra_links) == 3
