import numpy as np
import pandas as pd

from src.data import ranges_from_schema, run_quality_checks


def _df():
    return pd.DataFrame(
        {
            "aluno": ["a", "b", "b", "c"],
            "ano": [2022, 2022, 2022, 2023],
            "IDA": [5.0, 12.0, 12.0, np.nan],
            "alvo": [0, 1, 1, 0],
        }
    )


def test_quality_report_flags_problems():
    report = run_quality_checks(
        _df(), ranges={"IDA": (0, 10)}, key_columns=["aluno", "ano"], target="alvo"
    )
    assert report.n_rows == 4
    assert report.null_counts["IDA"] == 1
    assert report.duplicate_rows == 1
    assert report.duplicate_keys == 1
    assert report.out_of_range == {"IDA": 2}
    assert report.target_distribution == {0: 2, 1: 2}
    assert not report.passed


def test_clean_data_passes():
    df = _df().drop_duplicates().query("IDA <= 10 or IDA != IDA")
    report = run_quality_checks(df, ranges={"IDA": (0, 10)}, key_columns=["aluno", "ano"])
    assert report.passed


def test_ranges_from_schema(schema):
    ranges = ranges_from_schema(schema)
    assert ranges["inde"] == (0, 10)
    assert ranges["fase"] == (0, 10)
