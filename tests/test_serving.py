"""Modelo servido (regra da distância ao corte), registro e deploy, sem Spark nem workspace."""

import math

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features import lower_cut_distance
from src.predict import DISCLAIMER, InputValidationError
from src.serving import (
    OUTPUT_COLUMNS,
    DistanceRuleModel,
    RuleParams,
    deploy_endpoint,
    fit_rule,
    input_example,
    register_version,
    rule_distance,
    rule_probability,
    score_records,
    served_config,
    served_versions,
    wait_until_ready,
)
from tests.test_train import synthetic_gold


@pytest.fixture
def params():
    return RuleParams(intercept=0.2, coef=-2.0, threshold=0.3)


# ---------------------------------------------------------------------------
# Regra
# ---------------------------------------------------------------------------


def test_rule_distance_matches_feature_table():
    inde = pd.Series([5.5, 6.0, 6.4, 7.3, 8.0, 9.9, np.nan])
    expected = lower_cut_distance(inde, [6.0, 7.0, 8.0])
    got = rule_distance(inde.to_numpy(), (6.0, 7.0, 8.0))
    np.testing.assert_allclose(got, expected.to_numpy(), equal_nan=True)


def test_probability_falls_with_distance(params):
    prob = rule_probability(np.array([0.0, 0.5, 1.0, 2.0]), params)
    assert np.all(np.diff(prob) < 0)


def test_distance_for_threshold_crosses_threshold(params):
    d = params.distance_for_threshold
    assert rule_probability(np.array([d]), params)[0] == pytest.approx(params.threshold)


@pytest.mark.parametrize("bad", [{"threshold": 0.0}, {"threshold": 1.0}, {"coef": math.nan}])
def test_rule_params_reject_invalid(bad):
    base = {"intercept": 0.2, "coef": -2.0, "threshold": 0.3}
    with pytest.raises(ValueError):
        RuleParams(**{**base, **bad})


def test_score_records_output_is_interpretable(params, schema):
    out = score_records(
        [{"inde": 6.1, "fase": 2}, {"inde": 7.9, "fase": 4}, {"inde": 9.5, "fase": 7}],
        params,
        schema,
    )
    assert list(out.columns) == OUTPUT_COLUMNS
    assert list(out["pedra_atual"]) == ["Ágata", "Ametista", "Topázio"]
    np.testing.assert_allclose(out["dist_corte_inferior"], [0.1, 0.9, 1.5], atol=1e-4)
    assert out["sinal_de_atencao"].tolist() == [True, False, False]
    assert (out["probabilidade_queda"].between(0, 1)).all()
    assert (out["aviso"] == DISCLAIMER).all()
    assert "acima do limite de atenção" in out.loc[0, "leitura"]
    assert "abaixo do limite de atenção" in out.loc[1, "leitura"]


def test_alert_follows_threshold(params, schema):
    d = params.distance_for_threshold
    out = score_records(
        [{"inde": 6.0 + d - 0.01, "fase": 1}, {"inde": 6.0 + d + 0.01, "fase": 1}], params, schema
    )
    assert out["sinal_de_atencao"].tolist() == [True, False]


def test_score_records_accepts_dataframe_with_numpy_types(params, schema):
    df = pd.DataFrame({"inde": np.array([7.2]), "fase": np.array([3], dtype="int64")})
    out = score_records(df, params, schema)
    assert out.loc[0, "pedra_atual"] == "Ametista"


def test_quartzo_is_out_of_scope(params, schema):
    with pytest.raises(InputValidationError, match="Quartzo"):
        score_records([{"inde": 5.4, "fase": 2}], params, schema)


def test_schema_and_scope_errors_are_reported_together(params, schema):
    with pytest.raises(InputValidationError) as exc:
        score_records([{"inde": 5.4, "fase": 2}, {"inde": 7.8, "fase": 11}], params, schema)
    text = " | ".join(exc.value.errors)
    assert "registro 0" in text and "Quartzo" in text
    assert "registro 1" in text and "acima do máximo" in text


def test_input_example_is_synthetic_and_valid(params, schema):
    ex = input_example(schema)
    assert list(ex.columns) == ["inde", "fase"]
    assert len(score_records(ex, params, schema)) == 1


def test_model_predict_raises_bad_request(params, schema):
    mlflow = pytest.importorskip("mlflow")
    model = DistanceRuleModel(params, schema)
    out = model.predict(None, pd.DataFrame([{"inde": 7.0, "fase": 1}]))
    assert len(out) == 1
    with pytest.raises(mlflow.exceptions.MlflowException) as exc:
        model.predict(None, pd.DataFrame([{"inde": 15.0, "fase": 1}]))
    assert exc.value.get_http_status_code() == 400


# ---------------------------------------------------------------------------
# Ajuste (mesmo protocolo do baseline_dist_corte)
# ---------------------------------------------------------------------------


def test_fit_rule_follows_protocol():
    cfg = load_config()
    gold = synthetic_gold(cfg)
    fit = fit_rule(gold, cfg)
    assert fit.params.coef < 0  # mais longe do corte, menos risco
    assert 0 < fit.params.threshold < 1
    assert fit.params.cuts == (6.0, 7.0, 8.0)
    assert set(fit.metrics) == {"validacao", "teste"}
    assert fit.metrics["validacao"]["recall"] >= cfg["training"]["threshold"]["target_recall"]
    assert fit.metrics["teste"]["pr_auc"] > gold["queda_pedra"].mean()
    assert set(fit.reference.columns) == {
        "inde", "fase", "dist_corte_inferior", "probabilidade_queda"
    }
    assert len(fit.reference) == int((gold["split"] != "teste").sum())


def test_fit_rule_matches_notebook_02_baseline():
    from src.train import run_experiment

    cfg = load_config()
    cfg["validation"]["cv_folds"] = 3
    cfg["training"]["candidates"] = {
        "regressao_logistica": {"param_grid": {"C": [1.0]}}
    }
    gold = synthetic_gold(cfg)
    res = run_experiment(gold, cfg)
    fit = fit_rule(gold, cfg)
    base_val = res.validation["baseline_dist_corte"]
    base_test = res.test["baseline_dist_corte"]
    assert fit.params.threshold == pytest.approx(base_val.threshold)
    assert fit.metrics["validacao"]["pr_auc"] == pytest.approx(base_val.metrics["pr_auc"])
    assert fit.metrics["teste"]["pr_auc"] == pytest.approx(base_test.metrics["pr_auc"])


def test_log_and_load_rule_model(tmp_path, schema):
    mlflow = pytest.importorskip("mlflow")
    from src.serving import log_rule_model

    cfg = load_config()
    fit = fit_rule(synthetic_gold(cfg), cfg)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = mlflow.create_experiment("teste", artifact_location=(tmp_path / "art").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    try:
        logged = log_rule_model(fit, schema, tags={"git_commit": "abc"})
    finally:
        mlflow.end_run()
    run = mlflow.get_run(logged["run_id"])
    assert run.data.tags["papel"] == "servido"
    assert float(run.data.params["threshold"]) == pytest.approx(fit.params.threshold)
    assert "test_pr_auc" in run.data.metrics

    model = mlflow.pyfunc.load_model(logged["model_uri"])
    inputs = model.metadata.get_input_schema().input_names()
    assert inputs == ["inde", "fase"]
    out = model.predict(pd.DataFrame([{"inde": 6.2, "fase": 2}]))
    assert list(out.columns) == OUTPUT_COLUMNS
    with pytest.raises(mlflow.exceptions.MlflowException):
        model.predict(pd.DataFrame([{"inde": 5.0, "fase": 2}]))


# ---------------------------------------------------------------------------
# Registro e endpoint (clientes falsos)
# ---------------------------------------------------------------------------


class _Version:
    def __init__(self, version, run_id):
        self.version = str(version)
        self.run_id = run_id


class _FakeRegistry:
    def __init__(self):
        self.versions = []
        self.tags = {}
        self.descriptions = {}

    def search_model_versions(self, filter_string):
        return list(self.versions)

    def register(self, model_uri, name):
        v = _Version(len(self.versions) + 1, model_uri.split("/")[1])
        self.versions.append(v)
        return v

    def set_model_version_tag(self, name, version, key, value):
        self.tags.setdefault(version, {})[key] = value

    def update_model_version(self, name, version, description):
        self.descriptions[version] = description


def test_register_version_is_idempotent():
    reg = _FakeRegistry()
    v1 = register_version(
        reg, "m", "runs:/r1/model", "r1", {"quality_gate": "reprovado"}, "gb", reg.register
    )
    v2 = register_version(
        reg, "m", "runs:/r2/model", "r2", {"papel": "servido"}, "regra", reg.register
    )
    again = register_version(
        reg, "m", "runs:/r2/model", "r2", {"papel": "servido"}, "", reg.register
    )
    assert (v1.version, v2.version, again.version) == ("1", "2", "2")
    assert len(reg.versions) == 2
    assert reg.tags["1"] == {"quality_gate": "reprovado"}
    assert reg.descriptions == {"1": "gb", "2": "regra"}


class _FakeDeploy:
    def __init__(self, endpoint=None, states=()):
        self.endpoint = endpoint
        self.states = list(states)
        self.calls = []

    def get_endpoint(self, name):
        if self.states:
            ready, update = self.states.pop(0)
            return {"name": name, "state": {"ready": ready, "config_update": update}}
        if self.endpoint is None:
            raise RuntimeError("404 RESOURCE_DOES_NOT_EXIST")
        return self.endpoint

    def create_endpoint(self, name, config):
        self.calls.append(("create", name, config))

    def update_endpoint_config(self, endpoint, config):
        self.calls.append(("update", endpoint, config))


def test_served_config_uses_config():
    cfg = load_config()
    conf = served_config(cfg, "workspace.default.modelo_passos_magicos", 3)
    entity = conf["served_entities"][0]
    assert entity["entity_version"] == "3"
    assert entity["workload_size"] == cfg["serving"]["workload_size"]
    assert entity["scale_to_zero_enabled"] is True


def test_deploy_creates_updates_or_keeps():
    conf = served_config(load_config(), "m", 2)
    new = _FakeDeploy()
    assert deploy_endpoint(new, "ep", conf) == "criado"
    assert new.calls[0][0] == "create"

    def served(version):
        return {"config": {"served_entities": [{"entity_name": "m", "entity_version": version}]}}

    same = _FakeDeploy(served("2"))
    assert served_versions(same.endpoint) == [("m", "2")]
    assert deploy_endpoint(same, "ep", conf) == "sem_mudanca"
    assert same.calls == []

    old = _FakeDeploy(served("1"))
    assert deploy_endpoint(old, "ep", conf) == "atualizado"
    assert old.calls[0][0] == "update"


def test_wait_until_ready_polls_until_ready():
    deploy = _FakeDeploy(
        states=[("NOT_READY", "IN_PROGRESS"), ("READY", "IN_PROGRESS"), ("READY", "NOT_UPDATING")]
    )
    slept = []
    wait_until_ready(deploy, "ep", poll_s=5, sleep=slept.append, log=lambda _: None)
    assert slept == [5, 5]


def test_wait_until_ready_fails_and_times_out():
    failing = _FakeDeploy(states=[("NOT_READY", "UPDATE_FAILED")])
    with pytest.raises(RuntimeError):
        wait_until_ready(failing, "ep", sleep=lambda _: None, log=lambda _: None)
    slow = _FakeDeploy(states=[("NOT_READY", "IN_PROGRESS")] * 5)
    with pytest.raises(TimeoutError):
        wait_until_ready(slow, "ep", timeout_s=10, poll_s=5, sleep=lambda _: None,
                         log=lambda _: None)
