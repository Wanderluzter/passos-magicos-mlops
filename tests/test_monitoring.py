"""Log de previsões, drift e resumo operacional (sem Spark)."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.monitoring import (
    LOG_COLUMNS,
    drift_report,
    drift_status,
    log_predictions,
    operational_summary,
    population_stability_index,
    predictions_log,
)

_PRED = {
    "pedra_atual": "Ágata",
    "dist_corte_inferior": 0.15,
    "probabilidade_queda": 0.41,
    "sinal_de_atencao": True,
    "threshold": 0.3,
    "leitura": "texto",
    "aviso": "aviso",
}


def test_psi_identical_is_zero_and_shift_alerts():
    rng = np.random.default_rng(0)
    ref = rng.normal(7, 0.8, 2000)
    assert population_stability_index(ref, ref) == pytest.approx(0, abs=1e-6)
    assert drift_status(population_stability_index(ref, ref + 1.0)) == "alerta"


def test_predictions_log_ok_rows():
    at = datetime(2026, 12, 14, tzinfo=timezone.utc)
    log = predictions_log(
        [{"inde": 6.15, "fase": 2, "nome": "não deve ir para o log"}],
        [_PRED],
        "ep",
        "m",
        3,
        request_id="req-1",
        scored_at=at,
    )
    assert list(log.columns) == LOG_COLUMNS
    row = log.iloc[0]
    assert row["status"] == "ok" and pd.isna(row["erro"])
    assert row["model_version"] == "3" and row["request_id"] == "req-1"
    assert row["probabilidade_queda"] == 0.41 and bool(row["sinal_de_atencao"])
    assert "nome" not in log.columns and "leitura" not in log.columns


def test_predictions_log_refused_call():
    log = predictions_log(
        [{"inde": 5.0, "fase": 2}, {"inde": 7.0, "fase": 11}], None, "ep", "m", 3, error="400"
    )
    assert (log["status"] == "recusado").all()
    assert log["probabilidade_queda"].isna().all()
    assert log["request_id"].nunique() == 1


def test_predictions_log_checks_lengths():
    with pytest.raises(ValueError):
        predictions_log([{"inde": 7.0, "fase": 1}] * 2, [_PRED], "ep", "m", 1)


def test_operational_summary():
    ok = predictions_log([{"inde": 6.1, "fase": 1}] * 3, [_PRED] * 3, "ep", "m", 1)
    bad = predictions_log([{"inde": 5.0, "fase": 1}], None, "ep", "m", 1, error="400")
    summary = operational_summary(pd.concat([ok, bad], ignore_index=True))
    assert summary["registros"] == 4
    assert summary["chamadas"] == 2
    assert summary["taxa_recusa"] == pytest.approx(0.25)
    assert summary["taxa_alerta"] == pytest.approx(1.0)


def test_drift_report_statuses():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"inde": rng.normal(7, 0.8, 1000), "x": rng.normal(0, 1, 1000)})
    cur = pd.DataFrame({"inde": rng.normal(7, 0.8, 500), "x": rng.normal(1.5, 1, 500)})
    report = drift_report(ref, cur, ["inde", "x"]).set_index("coluna")
    assert report.loc["inde", "status"] == "estavel"
    assert report.loc["x", "status"] == "alerta"
    small = drift_report(ref, cur.head(5), ["inde"])
    assert small.loc[0, "status"] == "amostra_pequena" and np.isnan(small.loc[0, "psi"])


class _FakeWriter:
    def __init__(self, sink):
        self.sink = sink

    def mode(self, m):
        self.sink["mode"] = m
        return self

    def option(self, k, v):
        return self

    def saveAsTable(self, name):
        self.sink["table"] = name


class _FakeSparkDF:
    def __init__(self, sink):
        self.write = _FakeWriter(sink)


class _FakeSpark:
    def __init__(self):
        self.sink = {}

    def createDataFrame(self, df, schema):
        self.sink["df"] = df
        self.sink["schema"] = schema
        return _FakeSparkDF(self.sink)


def test_log_predictions_appends_to_table():
    spark = _FakeSpark()
    log = predictions_log([{"inde": 6.1, "fase": 1}], [_PRED], "ep", "m", 1)
    log_predictions(spark, log, "workspace.default.pede_predictions")
    assert spark.sink["mode"] == "append"
    assert spark.sink["table"] == "workspace.default.pede_predictions"
    assert list(spark.sink["df"].columns) == LOG_COLUMNS
    with pytest.raises(ValueError):
        log_predictions(spark, log.drop(columns=["status"]), "t")
