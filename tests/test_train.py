"""Treino, avaliação, quality gate e log no MLflow com uma base sintética (sem Spark)."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import (
    apply_quality_gate,
    calibration_table,
    classification_metrics,
    error_analysis,
    stage_gate,
    threshold_for_recall,
)
from src.features import TARGET, DerivedFeatures, LeakageError
from src.train import (
    MISSING_CATEGORY,
    aggregated_input_example,
    feature_lists,
    find_champion_run,
    log_experiment,
    make_candidate,
    prepare_features,
    run_experiment,
)


@pytest.fixture
def small_cfg():
    """Config real com grade e CV menores, para o teste rodar rápido."""
    cfg = copy.deepcopy(load_config())
    cfg["validation"]["cv_folds"] = 3
    for name, ccfg in cfg["training"]["candidates"].items():
        if ccfg.get("modelo", name) == "gradient_boosting":
            ccfg["param_grid"] = {"max_depth": [2], "max_iter": [50]}
        else:
            ccfg["param_grid"] = {"C": [0.1, 1.0]}
    return cfg


def synthetic_gold(cfg, n_per_split=160, seed=0):
    """Tabela gold sintética: alunos inventados, risco maior perto do corte inferior."""
    rng = np.random.default_rng(seed)
    numeric, categorical = feature_lists(cfg)
    parts = []
    for i, (t, split) in enumerate([(2022, "treino"), (2023, "validacao"), (2024, "teste")]):
        n = n_per_split
        inde = rng.uniform(6.0, 9.5, n)
        df = pd.DataFrame({c: rng.uniform(3, 10, n) for c in numeric})
        df["inde"] = inde
        df["pedra_ord"] = np.digitize(inde, [6, 7, 8]).astype(float)
        df["dist_corte_inferior"] = inde - np.floor(inde)
        df["fase"] = rng.integers(0, 8, n).astype(float)
        df["idade"] = rng.integers(8, 18, n).astype(float)
        df["defasagem"] = rng.integers(-2, 1, n).astype(float)
        df["anos_pm"] = rng.integers(0, 6, n).astype(float)
        if t == 2022:  # como na base real: sem IPP nem histórico em 2022
            df[["ipp", "inde_anterior", "delta_inde", "pedra_anterior"]] = np.nan
        df["instituicao_tipo"] = rng.choice(["publica", "privada", None], n, p=[0.8, 0.15, 0.05])
        df["genero"] = rng.choice(["F", "M"], n)
        logit = -0.3 - 2.5 * df["dist_corte_inferior"] + 0.3 * (7 - df["ieg"])
        df["queda_pedra"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
        df["ra"] = [f"RA-{j}" for j in range(n)]  # mesmos alunos em vários anos
        df["ano"] = t
        df["par"] = f"{t}->{t + 1}"
        df["split"] = split
        df["inde_t1"] = np.nan
        df["pedra_ord_t1"] = np.nan
        parts.append(df)
        assert i < 3
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Métricas e threshold
# ---------------------------------------------------------------------------


def test_threshold_for_recall_picks_highest_threshold_meeting_target():
    y = np.array([0, 1, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.6, 0.5, 0.3, 0.2])
    thr = threshold_for_recall(y, s, 2 / 3)
    assert thr == pytest.approx(0.6)
    assert classification_metrics(y, s, thr)["recall"] >= 2 / 3
    assert threshold_for_recall(y, s, 1.0) == pytest.approx(0.3)


def test_threshold_for_recall_rejects_invalid_input():
    with pytest.raises(ValueError):
        threshold_for_recall([0, 0], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        threshold_for_recall([0, 1], [0.1, 0.2], 0.0)


def test_metrics_include_confusion_alert_rate_and_brier_skill():
    y = np.array([0, 0, 1, 1])
    perfect = classification_metrics(y, np.array([0.0, 0.0, 1.0, 1.0]), 0.5)
    assert perfect["brier"] == 0 and perfect["brier_skill"] == pytest.approx(1.0)
    assert (perfect["tp"], perfect["fp"], perfect["fn"], perfect["tn"]) == (2, 0, 0, 2)
    assert perfect["taxa_alerta"] == 0.5
    constant = classification_metrics(y, np.full(4, 0.5), 0.5, reference_rate=0.5)
    assert constant["brier_skill"] == pytest.approx(0.0)


def test_calibration_table_bins_cover_all_rows():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=200)
    y = (rng.uniform(size=200) < p).astype(int)
    cal = calibration_table(y, p, n_bins=5)
    assert cal["n"].sum() == 200
    assert {"score_medio", "taxa_observada", "diferenca"} <= set(cal.columns)


def test_error_analysis_is_aggregated(small_cfg):
    gold = synthetic_gold(small_cfg)
    df = gold[gold["split"] == "teste"]
    y = df["queda_pedra"].to_numpy()
    out = error_analysis(df, y, np.linspace(0, 1, len(df)), threshold=0.5)
    assert "ra" not in out.columns
    for _, seg in out.groupby("segmento"):
        assert seg["n"].sum() == len(df)
        assert seg["positivos"].sum() == y.sum()


# ---------------------------------------------------------------------------
# Quality gate com vários baselines e duas etapas
# ---------------------------------------------------------------------------

GATE = {
    "primary_metric": "pr_auc",
    "compare_to": ["b1", "b2"],
    "stages": ["validacao", "teste"],
    "min_primary_metric": 0.0,
    "min_improvement_over_baseline": 0.01,
    "no_worse_than_baseline": ["roc_auc"],
    "secondary_constraints": {"recall": 0.6, "brier_skill": 0.0},
}
BASES = {"b1": {"pr_auc": 0.30, "roc_auc": 0.55}, "b2": {"pr_auc": 0.40, "roc_auc": 0.66}}
GOOD = {"pr_auc": 0.45, "roc_auc": 0.70, "recall": 0.7, "brier_skill": 0.05}


def test_stage_gate_compares_with_best_baseline():
    ok = stage_gate(GOOD, BASES, GATE)
    assert ok.approved
    assert ok.details["melhor_baseline"] == "b2"
    # bate o b1 mas não o b2 por 0,01
    not_enough = stage_gate({**GOOD, "pr_auc": 0.405}, BASES, GATE)
    assert not not_enough.approved
    assert not not_enough.checks["pr_auc_supera_baselines"]


def test_stage_gate_checks_roc_and_secondary_constraints():
    res = stage_gate({**GOOD, "roc_auc": 0.65, "brier_skill": -0.01}, BASES, GATE)
    assert not res.checks["roc_auc_nao_perde_dos_baselines"]
    assert not res.checks["brier_skill_minimo"]
    assert res.checks["recall_minimo"]


def test_stage_gate_requires_all_baselines():
    with pytest.raises(KeyError):
        stage_gate(GOOD, {"b1": BASES["b1"]}, GATE)


def test_gate_needs_every_stage():
    both = apply_quality_gate({"validacao": (GOOD, BASES), "teste": (GOOD, BASES)}, GATE)
    assert both.approved
    one_fails = apply_quality_gate(
        {"validacao": ({**GOOD, "pr_auc": 0.35}, BASES), "teste": (GOOD, BASES)}, GATE
    )
    assert not one_fails.approved
    assert one_fails.details["teste"]["aprovado"] is True
    with pytest.raises(KeyError):
        apply_quality_gate({"validacao": (GOOD, BASES)}, GATE)


def test_config_gate_is_defined():
    gate = load_config()["quality_gate"]
    assert gate["primary_metric"] == "pr_auc"
    assert set(gate["compare_to"]) == set(load_config()["training"]["baselines"])
    assert gate["stages"] == ["validacao", "teste"]


# ---------------------------------------------------------------------------
# Features e experimento
# ---------------------------------------------------------------------------


def test_prepare_features_types_and_no_identifiers(small_cfg):
    gold = synthetic_gold(small_cfg)
    X = prepare_features(gold, small_cfg)
    numeric, categorical = feature_lists(small_cfg)
    assert list(X.columns) == numeric + categorical
    assert not {"ra", "genero", "queda_pedra", "inde_t1", "split"} & set(X.columns)
    assert all(X[c].dtype == "float64" for c in numeric)
    assert MISSING_CATEGORY in set(X["instituicao_tipo"])


def test_feature_lists_block_fairness_and_forbidden(small_cfg):
    cfg = copy.deepcopy(small_cfg)
    cfg["features"]["categorical"] = ["instituicao_tipo", "genero"]
    with pytest.raises(LeakageError):
        feature_lists(cfg)
    cfg = copy.deepcopy(small_cfg)
    cfg["features"]["numeric"] = cfg["features"]["numeric"] + ["inde_t1"]
    with pytest.raises(LeakageError):
        feature_lists(cfg)


def test_input_example_is_aggregated(small_cfg):
    X = prepare_features(synthetic_gold(small_cfg), small_cfg)
    ex = aggregated_input_example(X)
    assert len(ex) == 1 and list(ex.columns) == list(X.columns)
    assert ex["inde"].iloc[0] == pytest.approx(X["inde"].median())


def test_run_experiment_follows_protocol(small_cfg):
    res = run_experiment(synthetic_gold(small_cfg), small_cfg)
    candidates = list(small_cfg["training"]["candidates"])
    baselines = list(small_cfg["training"]["baselines"])
    assert set(res.validation) == set(baselines + candidates)
    best = max(candidates, key=lambda n: res.validation[n].metrics["pr_auc"])
    assert res.champion == best
    # só baselines e campeão veem o teste, com o threshold escolhido na validação
    assert set(res.test) == {*baselines, res.champion}
    for name, mr in res.test.items():
        assert mr.threshold == res.validation[name].threshold
        assert mr.train_window == "2022->2023, 2023->2024"
        assert mr.eval_window == "2024->2025"
    assert res.validation[res.champion].metrics["recall"] >= 0.70
    assert set(res.gate.details) == {"validacao", "teste"}
    comp = res.comparison()
    assert len(comp) == len(baselines) + len(candidates) + len(res.test)
    assert comp["campeao"].sum() == 2
    assert "ra" not in res.errors["teste"].columns


def test_derived_features_values():
    X = pd.DataFrame(
        {"inde": [6.5, 7.9, 8.4, np.nan], "ida": [7.5, 7.0, 9.0, 5.0], "ieg": 8.0,
         "ips": 7.0, "ipv": 7.0, "iaa": 8.0, "ian": 5.0}
    )
    t = DerivedFeatures(cuts=(6.0, 7.0, 8.0), topo=10.0).fit(X)
    out = t.transform(X)
    assert np.allclose(out["dist_corte_superior"][:3], [0.5, 0.1, 1.6])
    assert np.allclose(out["posicao_faixa"][:3], [0.5, 0.9, 0.2])
    assert np.allclose(out["ida_menos_inde"][:3], [1.0, -0.9, 0.6])
    assert out.loc[3, ["dist_corte_superior", "posicao_faixa"]].isna().all()
    assert list(t.get_feature_names_out()) == list(out.columns)


def test_config_candidates_build_and_monotonic(small_cfg):
    for name in small_cfg["training"]["candidates"]:
        model = make_candidate(name, small_cfg)
        assert "clf" in model.named_steps
    cfg = copy.deepcopy(small_cfg)
    cfg["training"]["candidates"]["gb_mono"] = {
        "modelo": "gradient_boosting", "derivadas": True,
        "monotonico": {"dist_corte_inferior": -1},
    }
    gold = synthetic_gold(cfg)
    tr = gold[gold["split"] == "treino"]
    model = make_candidate("gb_mono", cfg).fit(prepare_features(tr, cfg), tr[TARGET])
    # com a restrição, afastar o aluno do corte de baixo nunca aumenta o risco
    X = prepare_features(tr.head(1), cfg)
    grid = pd.concat([X] * 6, ignore_index=True)
    grid["dist_corte_inferior"] = np.linspace(0.0, 1.0, 6)
    p = model.predict_proba(grid)[:, 1]
    assert np.all(np.diff(p) <= 1e-12)
    cfg["training"]["candidates"]["ruim"] = {"modelo": "gradient_boosting",
                                             "monotonico": {"nao_existe": -1}}
    with pytest.raises(KeyError):
        make_candidate("ruim", cfg)


def test_log_experiment_and_find_champion(small_cfg, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = mlflow.create_experiment("teste", artifact_location=(tmp_path / "art").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    res = run_experiment(synthetic_gold(small_cfg), small_cfg)
    try:
        parent = log_experiment(res, small_cfg, git_commit="abc123")
    finally:
        mlflow.end_run()
    client = mlflow.MlflowClient()
    p = client.get_run(parent)
    assert p.data.tags["champion_run_id"] == res.champion_test.run_id
    assert p.data.tags["quality_gate"] in {"aprovado", "reprovado"}
    champ = client.get_run(res.champion_test.run_id)
    assert champ.data.tags["papel"] == "campeao"
    assert champ.data.tags["git_commit"] == "abc123"
    assert "test_pr_auc" in champ.data.metrics and "val_pr_auc" in champ.data.metrics
    found = find_champion_run("teste", require_approved=False)
    assert found["run_id"] == res.champion_test.run_id
    approved = find_champion_run("teste", require_approved=True)
    assert (approved is not None) == res.gate.approved
    model = mlflow.pyfunc.load_model(found["model_uri"])
    out = np.asarray(model.predict(res.input_example))
    assert out.shape == (1, 2) and 0 <= out[0, 1] <= 1
