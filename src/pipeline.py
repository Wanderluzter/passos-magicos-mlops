"""Etapa de dados ponta a ponta: xlsx -> bronze -> silver -> gold + relatório de qualidade.

Usado pelo notebook 01 (que grava as tabelas Delta) e localmente:

    python -m src.pipeline "data/raw/BASE DE DADOS PEDE - DATATHON.xlsx"

A execução local só imprime agregados; nenhum dado de aluno é gravado.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config
from src.data import (
    bronze_column_map,
    bronze_frame,
    build_silver,
    pedra_concordance,
    ranges_from_config,
    raw_sheet_checks,
    read_pede_workbook,
    report_to_rows,
    run_quality_checks,
    silver_adjustment_rows,
)
from src.features import (
    TARGET,
    assert_no_leakage,
    build_feature_table,
    feature_columns,
    pair_population_counts,
    target_by_split,
)


@dataclass
class DataOutputs:
    """Tabelas produzidas pela etapa de dados."""

    bronze: pd.DataFrame
    bronze_columns: pd.DataFrame
    silver: pd.DataFrame
    ra_links: pd.DataFrame
    gold: pd.DataFrame
    quality: pd.DataFrame

    @property
    def passed(self) -> bool:
        """Silver e gold aprovadas nas checagens (sem duplicatas nem valores fora da faixa)."""
        q = self.quality
        aprovado = q[(q["checagem"] == "aprovado") & q["etapa"].isin(["silver", "gold"])]
        return bool(len(aprovado)) and bool((aprovado["valor"] == 1).all())


def run_data_pipeline(
    sheets: dict[int, pd.DataFrame], cfg: dict[str, Any] | None = None
) -> DataOutputs:
    """Roda bronze, silver, gold e as checagens a partir das abas já lidas."""
    cfg = cfg or load_config()
    data_cfg = cfg["data"]

    bronze = bronze_frame(sheets)
    silver, links = build_silver(sheets, data_cfg)

    ranges = ranges_from_config(data_cfg)
    rows = raw_sheet_checks(sheets)
    silver_report = run_quality_checks(silver, ranges=ranges, key_columns=["ra_harmonizado", "ano"])
    rows += report_to_rows(silver_report, "silver", "todos")
    rows += silver_adjustment_rows(silver, links)
    rows += pedra_concordance(silver)

    gold = build_feature_table(silver, cfg)
    assert_no_leakage(feature_columns(cfg), cfg["features"]["forbidden"])
    gold_ranges = {c: r for c, r in ranges.items() if c in gold.columns}
    gold_report = run_quality_checks(
        gold, ranges=gold_ranges, key_columns=["ra", "ano"], target=TARGET
    )
    rows += report_to_rows(gold_report, "gold", "todos")
    for spec in data_cfg["pairs"]:
        t = int(spec["t"])
        for name, value in pair_population_counts(silver, t, data_cfg).items():
            rows.append(
                {
                    "etapa": "gold",
                    "escopo": f"{t}->{t + 1}",
                    "checagem": name,
                    "coluna": None,
                    "valor": float(value),
                }
            )
    for r in target_by_split(gold).itertuples():
        for name in ("n", "positivos", "taxa"):
            rows.append(
                {
                    "etapa": "gold",
                    "escopo": r.par,
                    "checagem": f"alvo_{name}",
                    "coluna": r.split,
                    "valor": float(getattr(r, name)),
                }
            )

    quality = pd.DataFrame(rows, columns=["etapa", "escopo", "checagem", "coluna", "valor"])
    quality["coluna"] = quality["coluna"].astype(object).where(quality["coluna"].notna(), None)
    return DataOutputs(
        bronze=bronze,
        bronze_columns=bronze_column_map(sheets),
        silver=silver,
        ra_links=links,
        gold=gold,
        quality=quality,
    )


def run_from_file(path: str | Path, cfg: dict[str, Any] | None = None) -> DataOutputs:
    """Lê o .xlsx e roda a etapa de dados."""
    return run_data_pipeline(read_pede_workbook(path), cfg)


def summary(out: DataOutputs) -> str:
    """Resumo legível (só agregados) das checagens."""
    q = out.quality
    lines = ["== Bronze (por aba)"]
    raw = q[q["etapa"] == "bronze"]
    wide = raw[raw["coluna"].isna()].pivot(index="escopo", columns="checagem", values="valor")
    lines.append(wide.astype(int).to_string())
    oor = raw[(raw["checagem"] == "fora_de_0_a_10") & (raw["valor"] > 0)]
    if len(oor):
        lines.append("Indicadores fora de 0-10 na origem:")
        lines.append(oor[["escopo", "coluna", "valor"]].to_string(index=False))
    lines.append("\n== Silver")
    sil = q[q["etapa"] == "silver"]
    lines.append(sil.drop(columns="etapa").to_string(index=False))
    lines.append("\n== Gold (pares com alvo)")
    gold = q[(q["etapa"] == "gold") & (q["escopo"] != "todos")]
    lines.append(gold.pivot_table(index="escopo", columns="checagem", values="valor").to_string())
    gall = q[(q["etapa"] == "gold") & (q["escopo"] == "todos")]
    lines.append(gall.drop(columns=["etapa", "escopo"]).to_string(index=False))
    lines.append(f"\nAprovado (silver e gold): {out.passed}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Roda a etapa de dados localmente.")
    parser.add_argument("xlsx", help="caminho do BASE DE DADOS PEDE - DATATHON.xlsx")
    args = parser.parse_args(argv)
    out = run_from_file(args.xlsx)
    print(summary(out))


if __name__ == "__main__":
    main()
