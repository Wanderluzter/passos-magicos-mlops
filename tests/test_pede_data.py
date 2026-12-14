"""Regras de leitura e padronização da base PEDE (dados sintéticos)."""

import numpy as np
import pandas as pd
import pytest

from src.data import (
    bronze_column_map,
    bronze_frame,
    build_silver,
    clean_indicator,
    genero_codigo,
    harmonize_ano_ingresso,
    instituicao_tipo,
    link_renumbered_ra,
    parse_fase,
    parse_idade,
    pedra_from_inde,
    pedra_from_name,
    read_pede_workbook,
    sanitize_column,
    sheet_year,
    spark_ready,
    standardize_sheet,
)


def test_sanitize_column_for_delta():
    assert sanitize_column("Instituição de ensino") == "instituicao_de_ensino"
    assert sanitize_column("Nº Av") == "no_av"
    assert sanitize_column("Ativo/ Inativo.1") == "ativo_inativo_1"
    assert sanitize_column("Idade 22") == "idade_22"


def test_sheet_year():
    assert sheet_year("PEDE2023") == 2023
    assert sheet_year("Planilha1") is None


def test_idade_formatada_como_data():
    idade, era_data = parse_idade(pd.Series(["12", "1900-01-11 00:00:00", None, "1900-01-09"]))
    assert idade.tolist()[:2] == [12.0, 11.0]
    assert np.isnan(idade.iloc[2])
    assert idade.iloc[3] == 9.0
    assert era_data.tolist() == [False, True, False, True]


@pytest.mark.parametrize(
    "raw, expected",
    [("ALFA", 0), ("FASE 3", 3), ("4M", 4), ("11A", 11), ("7", 7), ("Fase 2 ", 2)],
)
def test_parse_fase(raw, expected):
    assert parse_fase(pd.Series([raw])).iloc[0] == expected


def test_parse_fase_invalid_is_nan():
    assert parse_fase(pd.Series(["xyz", None])).isna().all()


def test_pedra_from_name_handles_accents_and_invalid():
    out = pedra_from_name(
        pd.Series(["Quartzo", "Agata", "Ágata", "Ametista", "Topázio", "INCLUIR", None, "#N/A"])
    )
    assert out.tolist()[:5] == [0, 1, 1, 2, 3]
    assert out.iloc[5:].isna().all()


def test_pedra_from_inde_uses_lower_inclusive_cuts():
    inde = pd.Series([5.999, 6.0, 6.999, 7.0, 8.0, 9.5, np.nan])
    out = pedra_from_inde(inde, [6, 7, 8])
    assert out.tolist()[:6] == [0, 1, 1, 2, 3, 3]
    assert np.isnan(out.iloc[6])


def test_clean_indicator_tolerance():
    values = pd.Series([10.01, 10.002, 12.0, -0.01, 5.0, np.nan])
    out, near, far = clean_indicator(values, 0, 10, 0.05)
    assert out.tolist()[:2] == [10.0, 10.0]
    assert np.isnan(out.iloc[2])
    assert out.iloc[3] == 0.0 and out.iloc[4] == 5.0
    assert (near, far) == (3, 1)


def test_genero_e_instituicao():
    genero = genero_codigo(pd.Series(["Menina", "Masculino", None]))
    assert genero.tolist()[:2] == ["F", "M"] and pd.isna(genero.iloc[2])
    tipos = instituicao_tipo(
        pd.Series(
            [
                "Escola Pública",
                "Pública",
                "Rede Decisão",
                "Privada *Parcerias com Bolsa 100%",
                "Concluiu o 3º EM",
                "Bolsista Universitário *Formado (a)",
                "Nenhuma das opções acima",
                None,
            ]
        )
    )
    assert tipos.tolist()[:7] == [
        "publica",
        "publica",
        "privada",
        "privada",
        "concluiu_em",
        "concluiu_em",
        "outra",
    ]
    assert pd.isna(tipos.iloc[7])


def test_standardize_sheet_harmonizes_names(pede_sheets, data_cfg):
    s22 = standardize_sheet(2022, pede_sheets[2022], data_cfg)
    s23 = standardize_sheet(2023, pede_sheets[2023], data_cfg)
    assert list(s22.columns) == list(s23.columns)
    assert s22.loc[0, "mat"] == 6.0 and s23.loc[0, "mat"] == 6.0
    assert s22["ipp"].isna().all()  # 2022 não tem IPP
    assert s23.loc[0, "idade"] == 13.0 and bool(s23.loc[0, "idade_era_data"])
    assert s23.loc[0, "ipv"] == 10.0  # 10,01 ajustado para a borda
    assert s23.attrs["ajustes_faixa"]["ipv"] == (1, 0)
    assert s23.loc[0, "inde_anterior"] == 7.5
    assert s23.loc[4, "fase"] == 0  # ALFA


def test_standardize_sheet_drops_personal_identifiers(pede_sheets, data_cfg):
    s = standardize_sheet(2024, pede_sheets[2024], data_cfg)
    lowered = {c.lower() for c in s.columns}
    for col in ["nome", "nome_anonimizado", "avaliador1", "escola", "turma"]:
        assert col not in lowered


def test_pedra_incluir_is_recalculated_from_inde(pede_sheets, data_cfg):
    s = standardize_sheet(2024, pede_sheets[2024], data_cfg)
    row = s[s["ra"] == "RA-5"].iloc[0]
    assert np.isnan(row["pedra_registrada"])
    assert row["pedra_ord"] == 2  # INDE 7,0 = Ametista


def test_link_renumbered_ra_only_unique_pairs(pede_sheets, data_cfg):
    s24 = standardize_sheet(2024, pede_sheets[2024], data_cfg)
    s25 = standardize_sheet(2025, pede_sheets[2025], data_cfg)
    link = link_renumbered_ra(s24, s25)
    mapping = dict(zip(link["ra_novo"], link["ra_anterior"], strict=True))
    assert mapping == {"RA-50": "RA-1", "RA-51": "RA-2", "RA-53": "RA-5"}
    assert link.attrs["candidatos"] == 4


def test_build_silver_harmonized_ra(pede_sheets, data_cfg):
    silver, links = build_silver(pede_sheets, data_cfg)
    s25 = silver[silver["ano"] == 2025].set_index("ra")
    assert s25.loc["RA-50", "ra_harmonizado"] == "RA-1"
    assert s25.loc["RA-52", "ra_harmonizado"] == "RA-52@2025"  # ambíguo
    assert s25.loc["RA-1", "ra_harmonizado"] == "RA-1@2025"  # aluno novo, RA reaproveitado
    assert not silver.duplicated(["ra_harmonizado", "ano"]).any()
    assert len(links) == 3


def test_ano_ingresso_uses_only_past_history():
    silver = pd.DataFrame(
        {
            "ra_harmonizado": ["A", "A", "A", "B"],
            "ano": [2023, 2024, 2022, 2024],
            "ano_ingresso": [2018.0, 2021.0, 2019.0, 2021.0],
        }
    )
    out = harmonize_ano_ingresso(silver)
    # 2022 não enxerga o 2018 gravado em 2023 (seria olhar o futuro)
    assert out["ano_ingresso"].tolist() == [2018.0, 2018.0, 2019.0, 2021.0]
    assert out["anos_pm"].tolist() == [5.0, 6.0, 3.0, 3.0]
    assert out["ano_ingresso_registrado"].tolist() == [2018.0, 2021.0, 2019.0, 2021.0]


def test_read_workbook_and_bronze(tmp_path, pede_sheets):
    path = tmp_path / "base_sintetica.xlsx"
    with pd.ExcelWriter(path) as writer:
        for year, df in pede_sheets.items():
            df.to_excel(writer, sheet_name=f"PEDE{year}", index=False)
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="Notas", index=False)
    sheets = read_pede_workbook(path)
    assert list(sheets) == [2022, 2023, 2024, 2025]
    assert sheets[2023].loc[0, "RA"] == "RA-1"

    bronze = bronze_frame(sheets)
    assert len(bronze) == sum(len(d) for d in pede_sheets.values())
    assert {"ano", "ra", "inde_22", "instituicao_de_ensino"} <= set(bronze.columns)
    assert all(c == sanitize_column(c) for c in bronze.columns)
    assert bronze.loc[bronze["ano"] == 2022, "ipp"].isna().all()

    cmap = bronze_column_map(sheets)
    row = cmap[(cmap["ano"] == 2022) & (cmap["coluna_original"] == "Instituição de ensino")]
    assert row["coluna_bronze"].iloc[0] == "instituicao_de_ensino"


def test_spark_ready_types_and_nulls():
    df = pd.DataFrame(
        {
            "ano": pd.Series([2022, 2023], dtype="int64"),
            "inde": [7.5, np.nan],
            "flag": [True, False],
            "ra": ["RA-1", None],
        }
    )
    clean, ddl = spark_ready(df)
    assert ddl == "`ano` BIGINT, `inde` DOUBLE, `flag` BOOLEAN, `ra` STRING"
    assert clean.loc[1, "inde"] is None and clean.loc[1, "ra"] is None
