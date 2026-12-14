import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture
def schema():
    """Esquema de entrada do config (os testes acompanham mudanças no YAML)."""
    return load_config()["input_schema"]


@pytest.fixture
def valid_record():
    """Registro sintético válido para o esquema atual."""
    return {"IAN": 5.0, "IDA": 6.5, "IEG": 7.0, "IAA": 8.0, "IPS": 6.0, "IPP": 7.5, "fase": 2}


# ---------------------------------------------------------------------------
# Base PEDE sintética: mesmos nomes de coluna das abas reais, alunos inventados.
# ---------------------------------------------------------------------------


def _sheet(year: int, students: list[dict]) -> pd.DataFrame:
    """Monta uma aba PEDE<ano> sintética (tudo como texto, como em read_pede_workbook)."""
    if year == 2022:
        names = {
            "inde": "INDE 22",
            "pedra": "Pedra 22",
            "idade": "Idade 22",
            "mat": "Matem",
            "por": "Portug",
            "ing": "Inglês",
            "defas": "Defas",
            "fase_ideal": "Fase ideal",
            "nome": "Nome",
        }
    else:
        names = {
            "inde": f"INDE {year}",
            "pedra": f"Pedra {year}",
            "idade": "Idade",
            "mat": "Mat",
            "por": "Por",
            "ing": "Ing",
            "defas": "Defasagem",
            "fase_ideal": "Fase Ideal",
            "nome": "Nome Anonimizado",
        }
    rows = []
    for s in students:
        row = {
            "RA": s["ra"],
            "Fase": s.get("fase", "FASE 2" if year == 2023 else "2"),
            names["nome"]: f"Aluno-{s['ra']}",
            names["idade"]: s.get("idade", "12"),
            "Gênero": s.get("genero", "Menina" if year == 2022 else "Feminino"),
            "Ano ingresso": s.get("ingresso", "2020"),
            "Instituição de ensino": s.get("inst", "Pública"),
            names["inde"]: s.get("inde"),
            names["pedra"]: s.get("pedra"),
            "IAA": s.get("iaa", "8.0"),
            "IEG": "8.5",
            "IPS": "7.0",
            "IDA": s.get("ida", "6.0"),
            "IPV": s.get("ipv", "7.5"),
            "IAN": "5.0",
            names["mat"]: "6.0",
            names["por"]: "7.0",
            names["ing"]: None,
            names["defas"]: s.get("defas", "-1"),
            names["fase_ideal"]: "Fase 3 (7º e 8º ano)",
            "Avaliador1": "Avaliador-1",
        }
        if year >= 2023:
            row["IPP"] = "7.0"
            row[f"INDE {(year - 1) % 100}"] = s.get("inde_ant")
            row[f"Pedra {(year - 1) % 100}"] = s.get("pedra_ant")
        if year >= 2024:
            row["Escola"] = "Escola X"
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.astype(object).where(df.notna(), None)
    return df


@pytest.fixture
def data_cfg():
    return load_config()["data"]


@pytest.fixture
def full_cfg():
    return load_config()


@pytest.fixture
def pede_sheets():
    """Quatro abas sintéticas que exercitam as regras do pipeline.

    - A: Ametista em 2022 (7,5) cai para Ágata em 2023 (6,8) -> alvo 1.
    - B: Topázio em 2022 (8,4) fica Topázio em 2023 (8,1) -> alvo 0.
    - C: Quartzo em 2022 -> fora da população.
    - D: sem INDE em 2023 -> fora da população do par 2022->2023.
    - 2025 renumera o RA; liga por INDE 24 + gênero. RA-900 ambíguo (mesmo INDE 24 e gênero
      de dois alunos), RA-901 vai para a Casa Mágica (11A) -> fora.
    """
    s22 = _sheet(
        2022,
        [
            {"ra": "RA-1", "inde": "7.5", "pedra": "Ametista", "ingresso": "2018"},
            {"ra": "RA-2", "inde": "8.4", "pedra": "Topázio"},
            {"ra": "RA-3", "inde": "5.5", "pedra": "Quartzo"},
            {"ra": "RA-4", "inde": "6.5", "pedra": "Ágata"},
        ],
    )
    s23 = _sheet(
        2023,
        [
            {
                "ra": "RA-1",
                "inde": "6.8",
                "pedra": "Agata",
                "inde_ant": "7.5",
                "ingresso": "2018",
                "idade": "1900-01-13 00:00:00",
                "ipv": "10.01",
            },
            {"ra": "RA-2", "inde": "8.1", "pedra": "Topázio", "inde_ant": "8.4", "fase": "FASE 3"},
            {"ra": "RA-3", "inde": "5.9", "pedra": "Quartzo", "inde_ant": "5.5"},
            {"ra": "RA-4", "inde": None, "pedra": None, "inde_ant": "6.5"},
            {"ra": "RA-5", "inde": "7.2", "pedra": "Ametista", "fase": "ALFA"},
        ],
    )
    s24 = _sheet(
        2024,
        [
            {
                "ra": "RA-1",
                "inde": "7.1",
                "pedra": "Ametista",
                "inde_ant": "6.8",
                "ingresso": "2021",
                "fase": "3B",
            },
            {"ra": "RA-2", "inde": "7.9", "pedra": "Ametista", "inde_ant": "8.1", "fase": "4A"},
            {"ra": "RA-5", "inde": "7.0", "pedra": "INCLUIR", "inde_ant": "7.2", "fase": "1C"},
            {"ra": "RA-6", "inde": "6.6", "pedra": "Agata", "fase": "9", "iaa": "10.002"},
            {"ra": "RA-7", "inde": "6.6", "pedra": "Agata", "fase": "9"},
        ],
    )
    s25 = _sheet(
        2025,
        [
            # RA-1 (7,1 em 2024) -> RA-50 em 2025; cai para Ágata
            {"ra": "RA-50", "inde": "6.5", "pedra": "Agata", "inde_ant": "7.1", "fase": "4B"},
            # RA-2 (7,9) -> RA-51; sobe para Topázio
            {"ra": "RA-51", "inde": "8.2", "pedra": "Topázio", "inde_ant": "7.9", "fase": "5A"},
            # RA-6 e RA-7 têm o mesmo INDE 24 e gênero: ligação ambígua, fica sem par
            {"ra": "RA-52", "inde": "6.1", "pedra": "Agata", "inde_ant": "6.6", "fase": "10A"},
            # RA-5 (7,0) -> RA-53 na Casa Mágica: fora
            {"ra": "RA-53", "inde": "5.0", "pedra": "Quartzo", "inde_ant": "7.0", "fase": "11A"},
            # aluno novo cujo RA coincide com um RA antigo de outro aluno
            {"ra": "RA-1", "inde": "7.7", "pedra": "Ametista", "fase": "ALFA"},
        ],
    )
    return {2022: s22, 2023: s23, 2024: s24, 2025: s25}
