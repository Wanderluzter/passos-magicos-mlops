"""Treino, avaliação e rastreamento no MLflow (Requisitos 3, 4 e 6).

Protocolo (fixado em ``configs/config.yaml`` antes do treino):

1. **Validação** (escolha): cada modelo é ajustado no treino 2022->23, com hiperparâmetros
   escolhidos por GroupKFold por aluno dentro do treino, e avaliado na validação 2023->24.
   O threshold de cada modelo sai da validação (maior valor com recall >= alvo).
2. **Campeão**: entre os candidatos (não entre os baselines), o de maior PR-AUC na validação.
3. **Teste** (confirmação): o campeão e os baselines são retreinados em 2022->24 com os
   mesmos hiperparâmetros e avaliados uma única vez no teste 2024->25, com o threshold da
   validação. Os outros candidatos nunca veem o teste.
4. **Quality gate**: o campeão precisa passar nos critérios do config na validação e no teste.

A parte de cálculo (``run_experiment``) é pandas/scikit-learn puro e roda no CI. A parte de
MLflow (``log_experiment``) só registra o que foi calculado.

Uso local (MLflow num diretório temporário, fora do repositório; só agregados na tela)::

    python -m src.train "data/raw/BASE DE DADOS PEDE - DATATHON.xlsx"
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import REPO_ROOT, load_config
from src.evaluate import (
    GateResult,
    apply_quality_gate,
    calibration_table,
    classification_metrics,
    error_analysis,
    gate_table,
    threshold_for_recall,
)
from src.features import TARGET, DerivedFeatures, assert_no_leakage, build_preprocessor

SPLITS = ("treino", "validacao", "teste")
MISSING_CATEGORY = "sem informação"


# ---------------------------------------------------------------------------
# Versão do código
# ---------------------------------------------------------------------------


def git_commit_hash(repo_root: str | Path = REPO_ROOT) -> str | None:
    """Hash do commit atual (ou ``GIT_COMMIT`` do ambiente), para rastrear cada run."""
    env = os.environ.get("GIT_COMMIT")
    if env:
        return env
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def code_fingerprint(repo_root: str | Path = REPO_ROOT) -> str:
    """SHA-256 de ``src/*.py`` e ``configs/config.yaml``: identifica o código mesmo sem git."""
    root = Path(repo_root)
    h = hashlib.sha256()
    files = sorted((root / "src").glob("*.py")) + [root / "configs" / "config.yaml"]
    for path in files:
        if path.exists():
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Dados de entrada do modelo
# ---------------------------------------------------------------------------


def feature_lists(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Features numéricas e categóricas do config, já checadas contra vazamento."""
    numeric = list(cfg["features"]["numeric"])
    categorical = list(cfg["features"]["categorical"])
    forbidden = list(cfg["features"]["forbidden"]) + list(cfg["problem"]["id_columns"])
    forbidden += list(cfg["features"].get("fairness", []))  # gênero só para análise
    assert_no_leakage(numeric + categorical, forbidden)
    return numeric, categorical


def prepare_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Matriz X na ordem do config: numéricas em float64, categóricas em texto.

    Categórica vazia vira ``"sem informação"`` (o mesmo valor que o modelo implantado espera).
    """
    numeric, categorical = feature_lists(cfg)
    X = df[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in categorical:
        X[col] = X[col].astype("object").where(X[col].notna(), MISSING_CATEGORY).astype(str)
    return X


def split_frames(gold: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Separa a gold por ``split`` (treino, validacao, teste)."""
    missing = [s for s in SPLITS if s not in set(gold["split"])]
    if missing:
        raise ValueError(f"Splits ausentes na tabela de features: {missing}")
    return {s: gold[gold["split"] == s].reset_index(drop=True) for s in SPLITS}


def aggregated_input_example(X: pd.DataFrame) -> pd.DataFrame:
    """Exemplo de entrada sem dado de aluno: mediana das numéricas e moda das categóricas."""
    row = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            row[col] = float(X[col].median()) if X[col].notna().any() else float("nan")
        else:
            row[col] = str(X[col].mode().iloc[0]) if len(X[col].dropna()) else MISSING_CATEGORY
    return pd.DataFrame([row], columns=X.columns).astype(X.dtypes.to_dict())


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------


def make_baseline(feature: str) -> Pipeline:
    """Baseline de uma variável: regressão logística só com ``feature`` (mediana nos nulos).

    É monotônica na variável, então ordena os alunos igual à própria variável (com a direção
    aprendida no treino) e ainda devolve probabilidade, para comparar Brier e calibração.
    """
    select = ColumnTransformer(
        [("x", SimpleImputer(strategy="median"), [feature])], remainder="drop"
    )
    return Pipeline([("prep", select), ("clf", LogisticRegression(max_iter=1000))])


def _derived_step(cfg: dict[str, Any]) -> DerivedFeatures:
    return DerivedFeatures(cuts=tuple(float(c) for c in cfg["data"]["pedra_cuts"]))


def make_logistic(
    numeric: list[str],
    categorical: list[str],
    seed: int = 42,
    derived: DerivedFeatures | None = None,
) -> Pipeline:
    """Regressão logística com imputação, padronização e one-hot (ajustados só no treino).

    Com ``derived``, as features derivadas são calculadas no primeiro passo do Pipeline.
    """
    steps: list[tuple[str, Any]] = []
    if derived is not None:
        steps.append(("derivadas", derived))
        numeric = numeric + derived.new_columns()
    steps += [
        ("prep", build_preprocessor(numeric, categorical)),
        ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
    ]
    return Pipeline(steps)


def make_gradient_boosting(
    numeric: list[str],
    categorical: list[str],
    seed: int = 42,
    derived: DerivedFeatures | None = None,
    monotonic: dict[str, int] | None = None,
) -> Pipeline:
    """Gradient boosting raso (HistGradientBoosting trata nulos nas numéricas sozinho).

    ``monotonic`` força a direção do efeito de algumas features (ex.: ``-1`` em
    ``dist_corte_inferior``: mais longe do corte nunca aumenta o risco).
    """
    steps: list[tuple[str, Any]] = []
    if derived is not None:
        steps.append(("derivadas", derived))
        numeric = numeric + derived.new_columns()
    prep = ColumnTransformer(
        [
            # VarianceThreshold descarta colunas todas nulas ou constantes no treino (ipp e
            # histórico em 2022->23), que quebram o binning do HistGradientBoosting em
            # versões do scikit-learn anteriores à 1.10; os nulos das demais ficam como estão.
            ("num", VarianceThreshold(0.0), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
    clf = HistGradientBoostingClassifier(random_state=seed)
    if monotonic:
        unknown = sorted(set(monotonic) - set(numeric))
        if unknown:
            raise KeyError(f"Restrição monotônica em feature que não existe: {unknown}")
        prep.set_output(transform="pandas")
        clf.set_params(monotonic_cst={k: int(v) for k, v in monotonic.items()})
    return Pipeline([*steps, ("prep", prep), ("clf", clf)])


def make_candidate(name: str, cfg: dict[str, Any]) -> Pipeline:
    """Candidato pelo nome do config (``training.candidates``).

    Opções por candidato: ``modelo`` (tipo, padrão = o próprio nome), ``derivadas`` (liga as
    features derivadas da rodada 2) e ``monotonico`` (só gradient boosting).
    """
    numeric, categorical = feature_lists(cfg)
    seed = int(cfg["project"]["random_seed"])
    ccfg = (cfg["training"]["candidates"].get(name) or {}) if "training" in cfg else {}
    kind = ccfg.get("modelo", name)
    derived = _derived_step(cfg) if ccfg.get("derivadas") else None
    if kind == "regressao_logistica":
        return make_logistic(numeric, categorical, seed, derived=derived)
    if kind == "gradient_boosting":
        return make_gradient_boosting(
            numeric, categorical, seed, derived=derived, monotonic=ccfg.get("monotonico")
        )
    raise KeyError(
        f"Candidato desconhecido: {name} (modelo {kind}). "
        "Opções: regressao_logistica, gradient_boosting"
    )


def tune(
    model: Pipeline,
    param_grid: dict[str, list[Any]] | None,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> tuple[dict[str, Any], float, float]:
    """Escolhe hiperparâmetros por GroupKFold por aluno, só no treino (PR-AUC).

    Returns:
        (melhores parâmetros do classificador, PR-AUC média e desvio no CV).
    """
    cv = GroupKFold(n_splits=n_splits)
    if not param_grid:
        scores = cross_val_score(
            clone(model), X, y, groups=groups, cv=cv, scoring="average_precision"
        )
        return {}, float(scores.mean()), float(scores.std())
    grid = {f"clf__{k}": list(v) for k, v in param_grid.items()}
    search = GridSearchCV(clone(model), grid, scoring="average_precision", cv=cv, refit=False)
    search.fit(X, y, groups=groups)
    i = int(search.best_index_)
    best = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    return (
        best,
        float(search.cv_results_["mean_test_score"][i]),
        float(search.cv_results_["std_test_score"][i]),
    )


def with_params(model: Pipeline, params: dict[str, Any]) -> Pipeline:
    """Cópia não treinada do modelo com os hiperparâmetros do classificador."""
    return clone(model).set_params(**{f"clf__{k}": v for k, v in params.items()})


def feature_importance(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int = 42, n_repeats: int = 10
) -> pd.DataFrame:
    """Importância por permutação (queda de PR-AUC) nas colunas de entrada, mais coeficientes
    padronizados quando o modelo é uma regressão logística."""
    perm = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=seed
    )
    out = pd.DataFrame(
        {
            "feature": X.columns,
            "queda_pr_auc_media": perm.importances_mean,
            "queda_pr_auc_desvio": perm.importances_std,
        }
    )
    clf = model.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        names = model.named_steps["prep"].get_feature_names_out()
        coefs = pd.Series(clf.coef_[0], index=names)
        out["coeficiente_padronizado"] = [
            float(coefs.get(f"num__{f}", np.nan)) for f in out["feature"]
        ]
    return out.sort_values("queda_pr_auc_media", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Experimento (cálculo, sem MLflow)
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Um modelo numa etapa: parâmetros, métricas, threshold e o modelo treinado."""

    name: str
    kind: str  # "baseline" ou "candidato"
    stage: str  # "validacao" ou "teste"
    train_window: str
    eval_window: str
    params: dict[str, Any]
    cv_pr_auc_mean: float
    cv_pr_auc_std: float
    threshold: float
    metrics: dict[str, float]
    model: Pipeline
    y_true: np.ndarray
    y_score: np.ndarray
    run_id: str | None = None


@dataclass
class ExperimentResult:
    """Tudo o que o notebook 02 mostra e registra."""

    validation: dict[str, ModelResult]
    test: dict[str, ModelResult]
    champion: str
    gate: GateResult
    input_example: pd.DataFrame
    importance: pd.DataFrame
    errors: dict[str, pd.DataFrame]  # etapa -> análise de erros do campeão (agregada)
    calibration: dict[str, pd.DataFrame]  # etapa -> calibração do campeão
    sizes: dict[str, dict[str, float]]
    parent_run_id: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def champion_test(self) -> ModelResult:
        return self.test[self.champion]

    def comparison(self) -> pd.DataFrame:
        """Tabela de comparação: um modelo por linha, por etapa."""
        cols = ["roc_auc", "pr_auc", "recall", "precision", "f1", "taxa_alerta", "brier",
                "brier_skill", "threshold"]
        rows = []
        for res in list(self.validation.values()) + list(self.test.values()):
            row = {
                "etapa": res.stage,
                "modelo": res.name,
                "tipo": res.kind,
                "treino": res.train_window,
                "avaliacao": res.eval_window,
                "cv_pr_auc": res.cv_pr_auc_mean,
            }
            row.update({c: res.metrics.get(c, np.nan) for c in cols})
            row["campeao"] = res.name == self.champion
            rows.append(row)
        return pd.DataFrame(rows)


def _window(df: pd.DataFrame) -> str:
    return ", ".join(sorted(df["par"].astype(str).unique())) if "par" in df else ""


def run_experiment(gold: pd.DataFrame, cfg: dict[str, Any] | None = None) -> ExperimentResult:
    """Roda o protocolo completo sobre a tabela gold (``pede_features``)."""
    cfg = cfg or load_config()
    tcfg = cfg["training"]
    seed = int(cfg["project"]["random_seed"])
    n_splits = int(cfg["validation"].get("cv_folds", 5))
    target_recall = float(tcfg["threshold"]["target_recall"])
    group_col = cfg["problem"]["group_column"]

    frames = split_frames(gold)
    tr, va, te = frames["treino"], frames["validacao"], frames["teste"]
    trva = pd.concat([tr, va], ignore_index=True)
    parts = {"tr": tr, "va": va, "te": te, "trva": trva}
    X = {k: prepare_features(v, cfg) for k, v in parts.items()}
    y = {k: v[TARGET].astype(int) for k, v in parts.items()}
    rate_tr, rate_trva = float(y["tr"].mean()), float(y["trva"].mean())

    specs: list[tuple[str, str, Pipeline, dict | None]] = []
    for name, feat in tcfg["baselines"].items():
        specs.append((name, "baseline", make_baseline(feat), None))
    for name, ccfg in tcfg["candidates"].items():
        specs.append((name, "candidato", make_candidate(name, cfg), (ccfg or {}).get("param_grid")))

    validation: dict[str, ModelResult] = {}
    for name, kind, model, grid in specs:
        params, cv_mean, cv_std = tune(model, grid, X["tr"], y["tr"], tr[group_col], n_splits)
        fitted = with_params(model, params).fit(X["tr"], y["tr"])
        score = fitted.predict_proba(X["va"])[:, 1]
        thr = threshold_for_recall(y["va"], score, target_recall)
        validation[name] = ModelResult(
            name=name, kind=kind, stage="validacao", train_window=_window(tr),
            eval_window=_window(va), params=params, cv_pr_auc_mean=cv_mean,
            cv_pr_auc_std=cv_std, threshold=thr,
            metrics=classification_metrics(y["va"], score, thr, reference_rate=rate_tr),
            model=fitted, y_true=y["va"].to_numpy(), y_score=score,
        )

    metric = tcfg.get("selection_metric", "pr_auc")
    candidates = [n for n, r in validation.items() if r.kind == "candidato"]
    champion = max(candidates, key=lambda n: validation[n].metrics[metric])

    test: dict[str, ModelResult] = {}
    finalists = [n for n, r in validation.items() if r.kind == "baseline"] + [champion]
    model_by_name = {name: model for name, _, model, _ in specs}
    for name in finalists:
        v = validation[name]
        fit_X, fit_y = (X["trva"], y["trva"]) if tcfg.get("refit_on_train_and_validation", True) \
            else (X["tr"], y["tr"])
        fitted = with_params(model_by_name[name], v.params).fit(fit_X, fit_y)
        score = fitted.predict_proba(X["te"])[:, 1]
        test[name] = ModelResult(
            name=name, kind=v.kind, stage="teste", train_window=_window(trva),
            eval_window=_window(te), params=v.params, cv_pr_auc_mean=v.cv_pr_auc_mean,
            cv_pr_auc_std=v.cv_pr_auc_std, threshold=v.threshold,
            metrics=classification_metrics(y["te"], score, v.threshold, reference_rate=rate_trva),
            model=fitted, y_true=y["te"].to_numpy(), y_score=score,
        )

    gate_cfg = cfg["quality_gate"]
    names = list(gate_cfg.get("compare_to") or tcfg["baselines"].keys())
    gate = apply_quality_gate(
        {
            "validacao": (
                validation[champion].metrics,
                {n: validation[n].metrics for n in names},
            ),
            "teste": (test[champion].metrics, {n: test[n].metrics for n in names}),
        },
        gate_cfg,
    )

    v_ch, t_ch = validation[champion], test[champion]
    fairness = [c for c in cfg["features"].get("fairness", []) if c in gold.columns]
    seg_cols = list(dict.fromkeys(list(X["va"].columns) + fairness))
    errors = {
        "validacao": error_analysis(va[seg_cols], v_ch.y_true, v_ch.y_score, v_ch.threshold),
        "teste": error_analysis(te[seg_cols], t_ch.y_true, t_ch.y_score, t_ch.threshold),
    }
    calibration = {
        "validacao": calibration_table(v_ch.y_true, v_ch.y_score),
        "teste": calibration_table(t_ch.y_true, t_ch.y_score),
    }
    sizes = {
        s: {
            "n": float(len(f)),
            "positivos": float(f[TARGET].sum()),
            "taxa": float(f[TARGET].mean()),
        }
        for s, f in frames.items()
    }
    return ExperimentResult(
        validation=validation,
        test=test,
        champion=champion,
        gate=gate,
        input_example=aggregated_input_example(X["trva"]),
        importance=feature_importance(v_ch.model, X["va"], y["va"], seed=seed),
        errors=errors,
        calibration=calibration,
        sizes=sizes,
    )


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_curves(results: dict[str, ModelResult], kind: str, title: str):
    """Curvas ROC (``kind='roc'``) ou precisão-recall (``kind='pr'``) de vários modelos."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 5))
    for res in results.values():
        style = "--" if res.kind == "baseline" else "-"
        if kind == "roc":
            fpr, tpr, _ = roc_curve(res.y_true, res.y_score)
            ax.plot(fpr, tpr, style, label=f"{res.name} ({res.metrics['roc_auc']:.3f})")
        else:
            prec, rec, _ = precision_recall_curve(res.y_true, res.y_score)
            ax.plot(rec, prec, style, label=f"{res.name} ({res.metrics['pr_auc']:.3f})")
    any_res = next(iter(results.values()))
    if kind == "roc":
        ax.plot([0, 1], [0, 1], ":", color="gray")
        ax.set_xlabel("Taxa de falsos positivos")
        ax.set_ylabel("Recall")
    else:
        ax.axhline(any_res.y_true.mean(), ls=":", color="gray", label="taxa de positivos")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precisão")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def plot_calibration(table: pd.DataFrame, title: str):
    """Score médio x taxa observada por faixa (diagonal = calibração perfeita)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.plot(table["score_medio"], table["taxa_observada"], "o-")
    ax.set_xlabel("Probabilidade prevista (média da faixa)")
    ax.set_ylabel("Taxa observada de queda")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_confusion(metrics: dict[str, float], title: str):
    """Matriz de confusão no threshold escolhido."""
    plt = _plt()
    m = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["sem alerta", "alerta"])
    ax.set_yticks([0, 1], ["não caiu", "caiu"])
    ax.set_title(f"{title}\nthreshold {metrics['threshold']:.3f}")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------


def _log_sklearn_model(model, name: str, **kwargs):
    """``mlflow.sklearn.log_model`` compatível com MLflow 2 (artifact_path) e 3 (name)."""
    import mlflow.sklearn

    params = inspect.signature(mlflow.sklearn.log_model).parameters
    key = "name" if "name" in params else "artifact_path"
    if "skops_trusted_types" in params:
        # MLflow recente salva com skops, que só carrega tipos declarados como confiáveis.
        # O modelo é nosso (scikit-learn/numpy), então os tipos dele são declarados aqui.
        try:
            import skops.io as sio

            kwargs.setdefault(
                "skops_trusted_types", sio.get_untrusted_types(data=sio.dumps(model))
            )
        except ImportError:
            pass
    if "code_paths" in params:
        # o Pipeline pode ter transformadores do projeto (src.features.DerivedFeatures);
        # o pacote src vai junto com o modelo para o Model Serving conseguir carregá-lo.
        kwargs.setdefault("code_paths", [str(REPO_ROOT / "src")])
    return mlflow.sklearn.log_model(model, **{key: name}, **kwargs)


def _metric_dict(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_{k}": float(v)
        for k, v in metrics.items()
        if v is not None and np.isfinite(v)
    }


def _log_model_run(
    res: ExperimentResult,
    mr: ModelResult,
    tags: dict[str, str],
    log_model: bool,
    extra_metrics: dict[str, float] | None = None,
) -> str:
    import mlflow
    from mlflow.models import infer_signature

    prefix = "val" if mr.stage == "validacao" else "test"
    with mlflow.start_run(run_name=f"{mr.stage}_{mr.name}", nested=True) as run:
        mlflow.set_tags(
            {
                **tags,
                "etapa": mr.stage,
                "modelo": mr.name,
                "tipo": mr.kind,
                "janela_treino": mr.train_window,
                "janela_avaliacao": mr.eval_window,
            }
        )
        mlflow.log_params({**{f"clf_{k}": v for k, v in mr.params.items()}, "modelo": mr.name})
        mlflow.log_metrics(
            {
                **_metric_dict(mr.metrics, prefix),
                "cv_pr_auc_media": mr.cv_pr_auc_mean,
                "cv_pr_auc_desvio": mr.cv_pr_auc_std,
                **(extra_metrics or {}),
            }
        )
        plt = _plt()
        fig = plot_confusion(mr.metrics, f"{mr.name} · {mr.eval_window}")
        mlflow.log_figure(fig, "matriz_confusao.png")
        plt.close(fig)
        cal = calibration_table(mr.y_true, mr.y_score)
        mlflow.log_table(cal, "calibracao.json")
        fig = plot_calibration(cal, f"Calibração · {mr.name} · {mr.eval_window}")
        mlflow.log_figure(fig, "calibracao.png")
        plt.close(fig)
        if log_model:
            example = res.input_example
            signature = infer_signature(example, mr.model.predict_proba(example))
            info = _log_sklearn_model(
                mr.model,
                "model",
                signature=signature,
                input_example=example,
                pyfunc_predict_fn="predict_proba",
                metadata={
                    "threshold": float(mr.threshold),
                    "saida": "predict_proba: coluna 1 = probabilidade de queda de Pedra",
                    "janela_treino": mr.train_window,
                },
            )
            mlflow.set_tag("model_uri", info.model_uri)
        return run.info.run_id


def log_experiment(
    res: ExperimentResult,
    cfg: dict[str, Any] | None = None,
    git_commit: str | None = None,
    run_name: str = "02_treino_e_avaliacao",
) -> str:
    """Registra o experimento no MLflow: um run pai e runs filhos por modelo e etapa.

    O run do campeão no teste leva as tags ``papel=campeao`` e ``quality_gate`` e o modelo
    com assinatura e exemplo de entrada; é esse run que o notebook 03 registra no UC.

    Returns:
        run_id do run pai (o do campeão fica em ``res.champion_test.run_id`` e na tag
        ``champion_run_id`` do pai).
    """
    import mlflow

    cfg = cfg or load_config()
    commit = git_commit or git_commit_hash() or "desconhecido"
    gate_status = "aprovado" if res.gate.approved else "reprovado"
    base_tags = {"git_commit": commit, "code_sha256": code_fingerprint()}
    numeric, categorical = feature_lists(cfg)
    plt = _plt()

    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags(
            {
                **base_tags,
                "etapa": "02_treino_e_avaliacao",
                "campeao": res.champion,
                "quality_gate": gate_status,
                "teste_ja_visto": str(bool(cfg["training"].get("teste_ja_visto", False))).lower(),
            }
        )
        mlflow.log_params(
            {
                "alvo": cfg["problem"]["target"],
                "features_numericas": ",".join(numeric),
                "features_categoricas": ",".join(categorical),
                "selecao": cfg["training"].get("selection_metric", "pr_auc"),
                "recall_alvo": cfg["training"]["threshold"]["target_recall"],
                "cv_folds": cfg["validation"].get("cv_folds", 5),
                "seed": cfg["project"]["random_seed"],
                "rodada": cfg["training"].get("rodada", 1),
                "sklearn_version": sklearn.__version__,
                "mlflow_version": mlflow.__version__,
                **{f"n_{s}": int(v["n"]) for s, v in res.sizes.items()},
            }
        )
        mlflow.log_metrics({f"taxa_alvo_{s}": v["taxa"] for s, v in res.sizes.items()})
        mlflow.log_dict(cfg["quality_gate"], "quality_gate_criterios.json")
        mlflow.log_dict(cfg["training"], "protocolo_treino.json")

        for mr in res.validation.values():
            mr.run_id = _log_model_run(res, mr, base_tags, log_model=True)
        for name, mr in res.test.items():
            is_champ = name == res.champion
            tags = dict(base_tags)
            if is_champ:
                tags.update({"papel": "campeao", "quality_gate": gate_status})
            extra = _metric_dict(res.validation[name].metrics, "val") if is_champ else None
            mr.run_id = _log_model_run(res, mr, tags, log_model=is_champ, extra_metrics=extra)
            if is_champ:
                with mlflow.start_run(run_id=mr.run_id, nested=True):
                    mlflow.log_dict(res.gate.to_dict(), "quality_gate_resultado.json")
                    mlflow.log_table(res.errors["teste"], "analise_erros_teste.json")
                    mlflow.log_table(res.errors["validacao"], "analise_erros_validacao.json")
                    mlflow.log_table(res.importance, "importancia_features.json")

        comp = res.comparison()
        mlflow.log_table(comp, "comparacao_modelos.json")
        mlflow.log_table(gate_table(res.gate), "quality_gate_tabela.json")
        mlflow.log_dict(res.gate.to_dict(), "quality_gate_resultado.json")
        for r in comp.itertuples():
            for m in ("roc_auc", "pr_auc", "recall", "precision", "brier"):
                val = getattr(r, m)
                if np.isfinite(val):
                    stage = "val" if r.etapa == "validacao" else "test"
                    mlflow.log_metric(f"{stage}_{r.modelo}_{m}", float(val))
        for stage, results in (("validacao", res.validation), ("teste", res.test)):
            for kind in ("roc", "pr"):
                fig = plot_curves(results, kind, f"{kind.upper()} · {stage}")
                mlflow.log_figure(fig, f"curva_{kind}_{stage}.png")
                plt.close(fig)
        mlflow.set_tag("champion_run_id", res.champion_test.run_id)
        res.parent_run_id = parent.info.run_id
    return parent.info.run_id


def find_champion_run(
    experiment_name: str, require_approved: bool = True, client=None
) -> dict[str, Any] | None:
    """Run mais recente do campeão (tag ``papel=campeao``), para o notebook 03 registrar.

    Returns:
        ``{"run_id", "model_uri", "quality_gate", "modelo", "threshold"}`` ou ``None``.
    """
    import mlflow

    client = client or mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return None
    query = "tags.papel = 'campeao'"
    if require_approved:
        query += " and tags.quality_gate = 'aprovado'"
    runs = client.search_runs(
        [exp.experiment_id], filter_string=query, order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    run = runs[0]
    return {
        "run_id": run.info.run_id,
        "model_uri": run.data.tags.get("model_uri", f"runs:/{run.info.run_id}/model"),
        "quality_gate": run.data.tags.get("quality_gate"),
        "modelo": run.data.tags.get("modelo"),
        "threshold": run.data.metrics.get("test_threshold"),
    }


# ---------------------------------------------------------------------------
# Execução local
# ---------------------------------------------------------------------------


def summary(res: ExperimentResult) -> str:
    """Resumo legível (só agregados)."""
    comp = res.comparison()
    cols = ["etapa", "modelo", "tipo", "cv_pr_auc", "roc_auc", "pr_auc", "recall",
            "precision", "taxa_alerta", "brier_skill", "threshold"]
    lines = [
        "== Comparação", comp[cols].round(3).to_string(index=False),
        f"\nCampeão (maior PR-AUC na validação): {res.champion}",
        f"Hiperparâmetros: {res.validation[res.champion].params}",
        "\n== Quality gate", gate_table(res.gate).to_string(index=False),
        f"\nAprovado: {res.gate.approved}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> ExperimentResult:
    """Lê o xlsx, roda a etapa de dados e o treino, e registra num MLflow local temporário."""
    import mlflow

    from src.pipeline import run_from_file

    parser = argparse.ArgumentParser(description="Treino e avaliação locais.")
    parser.add_argument("xlsx", help="caminho do BASE DE DADOS PEDE - DATATHON.xlsx")
    parser.add_argument(
        "--mlflow-dir",
        default=None,
        help="diretório do MLflow local (padrão: um diretório temporário fora do repositório)",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="só calcula, sem MLflow")
    args = parser.parse_args(argv)

    cfg = load_config()
    gold = run_from_file(args.xlsx, cfg).gold
    res = run_experiment(gold, cfg)
    print(summary(res))
    if not args.no_mlflow:
        base = Path(args.mlflow_dir or tempfile.mkdtemp(prefix="mlflow-passos-"))
        if base.resolve().is_relative_to(REPO_ROOT.resolve()):
            raise SystemExit("Use um diretório do MLflow fora do repositório.")
        base.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{base / 'mlflow.db'}")
        name = cfg["mlflow"]["experiment_name"]
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=(base / "artifacts").as_uri())
        mlflow.set_experiment(name)
        parent = log_experiment(res, cfg)
        print(f"\nMLflow local: {base} | run pai {parent} | campeão {res.champion_test.run_id}")
    return res


if __name__ == "__main__":
    main()
