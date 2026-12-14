"""Ingestão, padronização e verificações de qualidade da base PEDE (Requisito 2).

Toda a lógica é em pandas para poder ser testada fora do Databricks. O notebook
``01_data_quality_and_features`` chama estas funções e só usa Spark para gravar as
tabelas Delta.

Camadas:
- **bronze**: as quatro abas do arquivo original, como vieram (todas as colunas como texto),
  com nomes de coluna saneados para o Delta e a coluna ``ano``.
- **silver**: uma linha por aluno-ano, colunas com o mesmo nome em todos os anos, tipos
  numéricos, Pedra recalculada pelo INDE e sem identificadores pessoais (nome, avaliadores,
  escola, turma).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Verificações genéricas de qualidade
# ---------------------------------------------------------------------------


@dataclass
class QualityReport:
    """Resultado consolidado das verificações de qualidade."""

    n_rows: int
    n_cols: int
    dtypes: dict[str, str]
    null_counts: dict[str, int]
    duplicate_rows: int
    duplicate_keys: int
    out_of_range: dict[str, int] = field(default_factory=dict)
    target_distribution: dict[Any, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """Critério mínimo: sem duplicatas e sem valores fora da faixa plausível."""
        return (
            self.duplicate_rows == 0
            and self.duplicate_keys == 0
            and not any(self.out_of_range.values())
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "passed": self.passed}


def load_raw(path: str | Path, sheet_name: str | int | None = 0) -> pd.DataFrame:
    """Lê um arquivo CSV ou Excel genérico (uso local)."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Formato não suportado: {path.suffix}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza nomes de colunas: sem espaços nas pontas e espaços internos como '_'."""
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    return out


def check_nulls(df: pd.DataFrame) -> dict[str, int]:
    """Conta nulos por coluna."""
    return {col: int(n) for col, n in df.isna().sum().items()}


def check_duplicates(df: pd.DataFrame, key_columns: list[str] | None = None) -> tuple[int, int]:
    """Retorna (linhas totalmente duplicadas, chaves duplicadas)."""
    full = int(df.duplicated().sum())
    keys = int(df.duplicated(subset=key_columns).sum()) if key_columns else 0
    return full, keys


def check_ranges(df: pd.DataFrame, ranges: dict[str, tuple[float, float]]) -> dict[str, int]:
    """Conta valores fora da faixa plausível [min, max] em cada coluna informada.

    Nulos não contam como fora da faixa (são tratados em ``check_nulls``).
    """
    result: dict[str, int] = {}
    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        result[col] = int(((values < lo) | (values > hi)).sum())
    return result


def target_distribution(df: pd.DataFrame, target: str | None) -> dict[Any, int]:
    """Distribuição do alvo (contagem por classe). Vazio se não houver alvo."""
    if not target or target not in df.columns:
        return {}
    return {k: int(v) for k, v in df[target].value_counts(dropna=False).items()}


def run_quality_checks(
    df: pd.DataFrame,
    ranges: dict[str, tuple[float, float]] | None = None,
    key_columns: list[str] | None = None,
    target: str | None = None,
) -> QualityReport:
    """Executa todas as verificações e devolve um ``QualityReport``."""
    full_dups, key_dups = check_duplicates(df, key_columns)
    return QualityReport(
        n_rows=len(df),
        n_cols=df.shape[1],
        dtypes={c: str(t) for c, t in df.dtypes.items()},
        null_counts=check_nulls(df),
        duplicate_rows=full_dups,
        duplicate_keys=key_dups,
        out_of_range=check_ranges(df, ranges or {}),
        target_distribution=target_distribution(df, target),
    )


def ranges_from_schema(input_schema: dict[str, dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Extrai as faixas plausíveis do ``input_schema`` do config."""
    return {
        col: (spec["min"], spec["max"])
        for col, spec in input_schema.items()
        if "min" in spec and "max" in spec
    }


def ranges_from_config(data_cfg: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Faixas plausíveis da silver, a partir de ``data.ranges`` do config."""
    return {col: (float(lo), float(hi)) for col, (lo, hi) in data_cfg["ranges"].items()}


def report_to_rows(report: QualityReport, etapa: str, escopo: str) -> list[dict[str, Any]]:
    """Achata um ``QualityReport`` em linhas (etapa, escopo, checagem, coluna, valor)."""

    def row(checagem: str, valor: float, coluna: str | None = None) -> dict[str, Any]:
        return {
            "etapa": etapa,
            "escopo": escopo,
            "checagem": checagem,
            "coluna": coluna,
            "valor": float(valor),
        }

    rows = [
        row("linhas", report.n_rows),
        row("linhas_duplicadas", report.duplicate_rows),
        row("chaves_duplicadas", report.duplicate_keys),
        row("aprovado", report.passed),
    ]
    rows += [row("nulos", n, c) for c, n in report.null_counts.items() if n]
    rows += [row("fora_da_faixa", n, c) for c, n in report.out_of_range.items()]
    rows += [row("alvo", n, str(k)) for k, n in report.target_distribution.items()]
    return rows


# ---------------------------------------------------------------------------
# Leitura da base PEDE (bronze)
# ---------------------------------------------------------------------------

SHEET_YEAR_RE = re.compile(r"(20\d{2})")

INDICATORS = ["iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian"]
GRADES = ["mat", "por", "ing"]

# coluna padronizada -> nomes possíveis nas abas (usa o primeiro que existir)
COLUMN_ALIASES: dict[str, list[str]] = {
    "ra": ["RA"],
    "fase_raw": ["Fase"],
    "fase_ideal_raw": ["Fase ideal", "Fase Ideal"],
    "genero_raw": ["Gênero"],
    "ano_ingresso": ["Ano ingresso"],
    "instituicao_raw": ["Instituição de ensino"],
    "idade_raw": ["Idade 22", "Idade"],
    "iaa": ["IAA"],
    "ieg": ["IEG"],
    "ips": ["IPS"],
    "ipp": ["IPP"],
    "ida": ["IDA"],
    "ipv": ["IPV"],
    "ian": ["IAN"],
    "mat": ["Matem", "Mat"],
    "por": ["Portug", "Por"],
    "ing": ["Inglês", "Ing"],
    "defasagem": ["Defas", "Defasagem"],
    "n_av": ["Nº Av"],
}

PEDRA_NAMES = ["Quartzo", "Ágata", "Ametista", "Topázio"]


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def sanitize_column(name: str) -> str:
    """Nome de coluna aceito pelo Delta: sem acento, minúsculo, só letras, dígitos e '_'."""
    text = _strip_accents(str(name)).lower().replace("º", "o")
    text = re.sub(r"[^0-9a-z]+", "_", text).strip("_")
    return text or "coluna"


def sheet_year(sheet_name: str) -> int | None:
    """Ano de uma aba ('PEDE2023' -> 2023). None se o nome não tiver ano."""
    m = SHEET_YEAR_RE.search(str(sheet_name))
    return int(m.group(1)) if m else None


def read_pede_workbook(path: str | Path) -> dict[int, pd.DataFrame]:
    """Lê todas as abas PEDE<ano> do .xlsx, com todas as células como texto.

    Ler como texto preserva o dado como veio (ex.: idades de 2023 gravadas como data) para
    que a padronização trate cada caso de forma explícita.
    """
    raw = pd.read_excel(path, sheet_name=None, dtype=str)
    sheets: dict[int, pd.DataFrame] = {}
    for name, df in raw.items():
        year = sheet_year(name)
        if year is None:
            continue
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.astype(object).where(df.notna(), None)
        df = df.map(lambda v: (v.strip() or None) if isinstance(v, str) else v)
        df = df.dropna(how="all")
        sheets[year] = df.reset_index(drop=True)
    return dict(sorted(sheets.items()))


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def bronze_frame(sheets: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Junta as abas num só DataFrame (bronze), com colunas saneadas e texto.

    Colunas que só existem em alguns anos ficam nulas nos outros. Os nomes originais
    ficam em ``bronze_column_map``.
    """
    frames = []
    for year, df in sheets.items():
        renamed = df.copy()
        renamed.columns = _unique([sanitize_column(c) for c in df.columns])
        renamed.insert(0, "ano", int(year))
        frames.append(renamed)
    out = pd.concat(frames, ignore_index=True, sort=False)
    text_cols = [c for c in out.columns if c != "ano"]
    out[text_cols] = out[text_cols].astype(object).where(out[text_cols].notna(), None)
    out["ano"] = out["ano"].astype("int64")
    return out


def bronze_column_map(sheets: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Tabela de correspondência: aba, coluna original, coluna na bronze."""
    rows = []
    for year, df in sheets.items():
        for orig, new in zip(
            df.columns, _unique([sanitize_column(c) for c in df.columns]), strict=True
        ):
            rows.append({"ano": int(year), "coluna_original": orig, "coluna_bronze": new})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Padronização (silver)
# ---------------------------------------------------------------------------


def _as_text(series: pd.Series) -> pd.Series:
    return series.astype(object).map(
        lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    )


def to_number(series: pd.Series) -> pd.Series:
    """Converte texto em número (aceita vírgula decimal). Inválidos viram NaN."""
    text = _as_text(series).map(lambda v: v.replace(",", ".") if isinstance(v, str) else None)
    return pd.to_numeric(text, errors="coerce").astype(float)


def parse_idade(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Idade em anos e marcação das células que vieram formatadas como data.

    No .xlsx de 2023, parte das idades foi gravada como data serial do Excel
    (ex.: '1900-01-11 00:00:00' = 11). Converte pelo número de dias desde 1899-12-31.
    """
    text = _as_text(series)
    as_date = text.map(lambda v: isinstance(v, str) and bool(re.match(r"^1900-\d{2}-\d{2}", v)))
    as_date = as_date.astype(bool)
    dates = pd.to_datetime(
        text.where(as_date).map(lambda v: v[:10] if isinstance(v, str) else None),
        errors="coerce",
        format="%Y-%m-%d",
    )
    from_date = (dates - pd.Timestamp("1899-12-31")).dt.days.astype(float)
    numeric = to_number(text.where(~as_date))
    return numeric.fillna(from_date), as_date


def parse_fase(series: pd.Series) -> pd.Series:
    """Número da fase: 'ALFA' -> 0, 'FASE 3' -> 3, '4M' (turma) -> 4, '11A' -> 11."""

    def one(v: Any) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        s = _strip_accents(str(v)).upper().replace("FASE", "").strip()
        if s.startswith("ALFA"):
            return 0.0
        m = re.match(r"^(\d+)", s)
        return float(m.group(1)) if m else np.nan

    return series.astype(object).map(one).astype(float)


_PEDRA_ORDER = {sanitize_column(n): float(i) for i, n in enumerate(PEDRA_NAMES)}


def pedra_from_name(series: pd.Series) -> pd.Series:
    """Pedra registrada como ordinal (Quartzo 0 … Topázio 3); 'INCLUIR', '#N/A' viram NaN."""
    return (
        series.astype(object)
        .map(
            lambda v: _PEDRA_ORDER.get(sanitize_column(v), np.nan) if isinstance(v, str) else np.nan
        )
        .astype(float)
    )


def pedra_from_inde(inde: pd.Series, cuts: list[float]) -> pd.Series:
    """Pedra derivada do INDE pelos cortes (padrão 6, 7, 8): ordinal 0 a 3, NaN se sem INDE."""
    bins = [-np.inf, *cuts, np.inf]
    return pd.cut(inde, bins, right=False, labels=False).astype(float)


def genero_codigo(series: pd.Series) -> pd.Series:
    """'Menina'/'Feminino' -> 'F'; 'Menino'/'Masculino' -> 'M'."""
    mapping = {"menina": "F", "feminino": "F", "menino": "M", "masculino": "M"}
    return series.astype(object).map(
        lambda v: mapping.get(sanitize_column(v)) if isinstance(v, str) else None
    )


def instituicao_tipo(series: pd.Series) -> pd.Series:
    """Agrupa o tipo de instituição em publica, privada, concluiu_em ou outra."""

    def one(v: Any) -> str | None:
        if not isinstance(v, str):
            return None
        s = sanitize_column(v)
        if "publica" in s:
            return "publica"
        if "privada" in s or "rede_decisao" in s or "jp_ii" in s:
            return "privada"
        if "concluiu" in s or "universitario" in s or "formado" in s:
            return "concluiu_em"
        return "outra"

    return series.astype(object).map(one)


def _pick(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series([None] * len(df), index=df.index, dtype=object)


def clean_indicator(
    values: pd.Series, lo: float, hi: float, tolerance: float
) -> tuple[pd.Series, int, int]:
    """Ajusta arredondamentos na borda da faixa e anula valores impossíveis.

    Retorna (valores limpos, quantos foram ajustados para a borda, quantos foram anulados).
    Ex.: IPV 10,01 vira 10,0 (ajuste); IDA 12 vira NaN (fora da faixa além da tolerância).
    """
    v = values.astype(float)
    near = ((v < lo) & (v >= lo - tolerance)) | ((v > hi) & (v <= hi + tolerance))
    far = (v < lo - tolerance) | (v > hi + tolerance)
    out = v.clip(lower=lo, upper=hi).where(~far)
    return out, int(near.sum()), int(far.sum())


def standardize_sheet(year: int, df: pd.DataFrame, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """Uma aba do PEDE -> silver (uma linha por aluno do ano, nomes iguais entre anos).

    Não carrega identificadores pessoais (nome, data de nascimento, avaliadores, escola,
    turma) nem colunas vazias de 2023 em diante (Atingiu PV, Indicado, recomendações).
    """
    lo, hi = (float(x) for x in data_cfg["indicator_range"])
    tol = float(data_cfg.get("range_tolerance", 0.0))
    cuts = [float(c) for c in data_cfg["pedra_cuts"]]
    yy = year % 100
    prev, prev_yy = year - 1, (year - 1) % 100

    out = pd.DataFrame(index=df.index)
    out["ra"] = _pick(df, COLUMN_ALIASES["ra"]).astype(object)
    out["ano"] = int(year)
    out["fase_raw"] = _pick(df, COLUMN_ALIASES["fase_raw"]).astype(object)
    out["fase"] = parse_fase(out["fase_raw"])
    fase_ideal_txt = (
        _pick(df, COLUMN_ALIASES["fase_ideal_raw"])
        .astype(object)
        .map(lambda v: v.split("(")[0] if isinstance(v, str) else None)
    )
    out["fase_ideal"] = parse_fase(fase_ideal_txt)
    out["genero"] = genero_codigo(_pick(df, COLUMN_ALIASES["genero_raw"]))
    out["instituicao_tipo"] = instituicao_tipo(_pick(df, COLUMN_ALIASES["instituicao_raw"]))
    out["ano_ingresso"] = to_number(_pick(df, COLUMN_ALIASES["ano_ingresso"]))
    out["anos_pm"] = year - out["ano_ingresso"]
    idade, idade_data = parse_idade(_pick(df, COLUMN_ALIASES["idade_raw"]))
    out["idade"] = idade
    out["idade_era_data"] = idade_data

    out["inde"] = to_number(_pick(df, [f"INDE {year}", f"INDE {yy}"]))
    out["pedra_registrada"] = pedra_from_name(_pick(df, [f"Pedra {year}", f"Pedra {yy}"]))
    out["pedra_ord"] = pedra_from_inde(out["inde"], cuts)

    adjusted = {}
    for col in INDICATORS + GRADES:
        values, n_near, n_far = clean_indicator(
            to_number(_pick(df, COLUMN_ALIASES[col])), lo, hi, tol
        )
        out[col] = values
        adjusted[col] = (n_near, n_far)
    out["defasagem"] = to_number(_pick(df, COLUMN_ALIASES["defasagem"]))
    out["n_av"] = to_number(_pick(df, COLUMN_ALIASES["n_av"]))

    # histórico registrado na própria aba (ano anterior): é passado, pode virar feature
    out["inde_anterior"] = to_number(_pick(df, [f"INDE {prev_yy}", f"INDE {prev}"]))
    out["pedra_anterior"] = pedra_from_name(_pick(df, [f"Pedra {prev_yy}", f"Pedra {prev}"]))

    out = out.reset_index(drop=True)
    out.attrs["ajustes_faixa"] = adjusted
    return out


def link_renumbered_ra(prev: pd.DataFrame, curr: pd.DataFrame) -> pd.DataFrame:
    """Liga os RA de um ano que renumerou os alunos (2025) aos RA do ano anterior.

    Chave: INDE do ano anterior registrado no histórico da aba nova + gênero, igual ao
    INDE + gênero do aluno na aba anterior. Só entram pares únicos dos dois lados.
    """
    a = curr.loc[curr["inde_anterior"].notna(), ["ra", "ano", "inde_anterior", "genero"]].copy()
    a["k"] = a["inde_anterior"].round(4)
    b = prev.loc[prev["inde"].notna(), ["ra", "inde", "genero"]].copy()
    b["k"] = b["inde"].round(4)
    m = a.merge(b, on=["k", "genero"], suffixes=("_novo", "_anterior"))
    n_new = m.groupby("ra_novo")["ra_anterior"].transform("count")
    n_old = m.groupby("ra_anterior")["ra_novo"].transform("count")
    m = m[(n_new == 1) & (n_old == 1)]
    out = m[["ano", "ra_novo", "ra_anterior"]].reset_index(drop=True)
    out["ano"] = out["ano"].astype("int64")
    out.attrs["candidatos"] = int(len(a))
    return out


def harmonize_ra(silver: pd.DataFrame, links: list[pd.DataFrame]) -> pd.Series:
    """RA comum a todos os anos.

    Nos anos renumerados, usa o RA do ano anterior quando a ligação é única; o aluno sem
    ligação recebe ``<RA>@<ano>`` para não colidir com o RA antigo de outro aluno.
    """
    ra = silver["ra"].astype(object).copy()
    for link in links:
        year = int(link.attrs.get("ano", link["ano"].iloc[0] if len(link) else -1))
        mapping = dict(zip(link["ra_novo"], link["ra_anterior"], strict=True))
        is_year = silver["ano"] == year
        ra[is_year] = silver.loc[is_year, "ra"].map(
            lambda r, y=year, mp=mapping: mp.get(r, f"{r}@{y}")
        )
    return ra


def harmonize_ano_ingresso(silver: pd.DataFrame) -> pd.DataFrame:
    """Usa o menor ano de ingresso já registrado para o aluno até o ano da linha.

    A partir de 2024 a base grava "2021" para quem entrou em 2021 ou antes (ex.: quem tinha
    ingresso 2016 em 2023 aparece com 2021 em 2024). Olhar só anos anteriores ou o próprio
    ano mantém a regra sem vazamento. ``ano_ingresso_registrado`` guarda o valor original.
    """
    out = silver.copy()
    out["_ordem"] = np.arange(len(out))
    out = out.sort_values(["ra_harmonizado", "ano"])
    out["ano_ingresso_registrado"] = out["ano_ingresso"]
    out["ano_ingresso"] = out.groupby("ra_harmonizado")["ano_ingresso"].cummin()
    out["anos_pm"] = out["ano"] - out["ano_ingresso"]
    out = out.sort_values("_ordem").drop(columns="_ordem").reset_index(drop=True)
    return out


def build_silver(
    sheets: dict[int, pd.DataFrame], data_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Silver de todos os anos e a tabela de ligação de RA dos anos renumerados.

    A silver ganha ``ra_harmonizado``, que identifica o mesmo aluno em todos os anos.
    """
    parts = {year: standardize_sheet(year, df, data_cfg) for year, df in sheets.items()}
    links = []
    for year in data_cfg.get("renumbered_ra_years", []):
        year = int(year)
        if year in parts and year - 1 in parts:
            link = link_renumbered_ra(parts[year - 1], parts[year])
            link.attrs["ano"] = year
            links.append(link)
    silver = pd.concat(parts.values(), ignore_index=True)
    silver.insert(1, "ra_harmonizado", harmonize_ra(silver, links))
    silver = harmonize_ano_ingresso(silver)
    silver.attrs["ajustes_faixa"] = {y: p.attrs["ajustes_faixa"] for y, p in parts.items()}
    silver.attrs["ligacao_candidatos"] = {
        int(link.attrs["ano"]): link.attrs.get("candidatos", 0) for link in links
    }
    link_table = (
        pd.concat(links, ignore_index=True)
        if links
        else pd.DataFrame({"ano": pd.Series(dtype="int64"), "ra_novo": [], "ra_anterior": []})
    )
    return silver, link_table


# ---------------------------------------------------------------------------
# Checagens específicas da base
# ---------------------------------------------------------------------------


def _row(etapa: str, escopo: Any, checagem: str, valor: float, coluna: str | None = None):
    return {
        "etapa": etapa,
        "escopo": str(escopo),
        "checagem": checagem,
        "coluna": coluna,
        "valor": float(valor),
    }


def raw_sheet_checks(sheets: dict[int, pd.DataFrame]) -> list[dict[str, Any]]:
    """Achados da base original, por aba, antes de qualquer limpeza."""
    rows: list[dict[str, Any]] = []
    for year, df in sheets.items():
        yy = year % 100
        rows.append(_row("bronze", year, "linhas", len(df)))
        rows.append(_row("bronze", year, "colunas", df.shape[1]))
        ra = _pick(df, ["RA"])
        rows.append(_row("bronze", year, "ra_nulo", ra.isna().sum()))
        rows.append(_row("bronze", year, "ra_duplicado", ra.dropna().duplicated().sum()))
        rows.append(_row("bronze", year, "linhas_duplicadas", df.duplicated().sum()))
        inde = to_number(_pick(df, [f"INDE {year}", f"INDE {yy}"]))
        rows.append(_row("bronze", year, "inde_nulo", inde.isna().sum()))
        pedra = _pick(df, [f"Pedra {year}", f"Pedra {yy}"])
        rows.append(_row("bronze", year, "pedra_nula", pedra.isna().sum()))
        invalid = pedra.notna() & pedra_from_name(pedra).isna()
        rows.append(_row("bronze", year, "pedra_texto_invalido", invalid.sum()))
        _, idade_data = parse_idade(_pick(df, COLUMN_ALIASES["idade_raw"]))
        rows.append(_row("bronze", year, "idade_formatada_como_data", idade_data.sum()))
        for col in INDICATORS + GRADES:
            values = to_number(_pick(df, COLUMN_ALIASES[col]))
            rows.append(_row("bronze", year, "nulos", values.isna().sum(), col))
            rows.append(
                _row("bronze", year, "fora_de_0_a_10", ((values < 0) | (values > 10)).sum(), col)
            )
    return rows


def pedra_concordance(silver: pd.DataFrame) -> list[dict[str, Any]]:
    """% em que a Pedra registrada bate com a Pedra recalculada pelo INDE, por ano."""
    rows = []
    for year, d in silver.groupby("ano"):
        both = d["pedra_registrada"].notna() & d["pedra_ord"].notna()
        if not both.any():
            continue
        same = (d.loc[both, "pedra_registrada"] == d.loc[both, "pedra_ord"]).mean()
        rows.append(
            _row(
                "silver",
                year,
                "pedra_registrada_igual_recalculada_pct",
                round(float(same) * 100, 1),
                "pedra_ord",
            )
        )
    return rows


def silver_adjustment_rows(silver: pd.DataFrame, link_table: pd.DataFrame) -> list[dict]:
    """Valores de indicador ajustados ou anulados e alunos ligados nos anos renumerados."""
    rows = []
    for year, cols in silver.attrs.get("ajustes_faixa", {}).items():
        for col, (n_near, n_far) in cols.items():
            if n_near:
                rows.append(_row("silver", year, "ajustado_para_borda", n_near, col))
            if n_far:
                rows.append(_row("silver", year, "anulado_fora_da_faixa", n_far, col))
    if "ano_ingresso_registrado" in silver.columns:
        changed = silver["ano_ingresso"] != silver["ano_ingresso_registrado"]
        changed &= silver["ano_ingresso_registrado"].notna()
        for year, n in silver[changed].groupby("ano").size().items():
            rows.append(
                _row("silver", year, "ano_ingresso_corrigido_pelo_historico", n, "ano_ingresso")
            )
    for year, candidatos in silver.attrs.get("ligacao_candidatos", {}).items():
        ligados = int((link_table["ano"] == year).sum())
        rows.append(
            _row("silver", year, "ra_com_historico_para_ligar", candidatos, "ra_harmonizado")
        )
        rows.append(_row("silver", year, "ra_ligado_ao_ano_anterior", ligados, "ra_harmonizado"))
    return rows


# ---------------------------------------------------------------------------
# Spark
# ---------------------------------------------------------------------------


def spark_ready(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Prepara um DataFrame pandas para ``spark.createDataFrame``.

    Devolve o DataFrame com nulos como ``None`` (o Delta grava NULL, não NaN) e o esquema
    em DDL: inteiros sem nulo -> BIGINT, números -> DOUBLE, bool -> BOOLEAN, resto -> STRING.
    """
    ddl = []
    for col, dtype in df.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            kind = "BOOLEAN"
        elif pd.api.types.is_integer_dtype(dtype):
            kind = "BIGINT"
        elif pd.api.types.is_numeric_dtype(dtype):
            kind = "DOUBLE"
        else:
            kind = "STRING"
        ddl.append(f"`{col}` {kind}")
    clean = df.astype(object).where(df.notna(), None)
    return clean, ", ".join(ddl)
