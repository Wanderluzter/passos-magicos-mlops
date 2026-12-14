"""Modelo servido no endpoint: a regra da distância ao corte (Requisitos 5, 7 e 8).

Por que a regra e não o gradient boosting: o quality gate (definido antes do treino) reprovou
os candidatos nas rodadas 1 e 2, porque perdem da distância ao corte na validação 2023->24.
Pelo próprio gate, a versão que pode ser promovida é a referência que venceu: a regressão
logística de uma variável sobre ``dist_corte_inferior`` (o ``baseline_dist_corte`` do
notebook 02). O gradient boosting é registrado como candidato reprovado, só para
rastreabilidade, sem o alias ``champion``.

A regra cabe em quatro números (cortes da Pedra, intercepto, coeficiente e threshold), então
o modelo servido não carrega pickle de scikit-learn: é um ``mlflow.pyfunc.PythonModel`` com
esses parâmetros, validação de entrada e uma saída que explica o sinal.

Entrada do endpoint (``input_schema`` do config): ``inde`` e ``fase`` do aluno no
fechamento do PEDE do ano t. A distância ao corte e a Pedra atual são calculadas aqui.

Este módulo é carregado pelo Model Serving (vai junto via ``code_paths``), por isso só
depende de numpy, pandas e mlflow na hora da inferência. scikit-learn só é usado em
``fit_rule``, no notebook.
"""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.predict import DISCLAIMER, InputValidationError, validate_input

try:  # o Model Serving e o notebook têm mlflow; os testes sem mlflow usam a base vazia
    from mlflow.pyfunc import PythonModel as _PythonModelBase
except ImportError:  # pragma: no cover
    _PythonModelBase = object

RULE_FEATURE = "dist_corte_inferior"
RULE_NAME = "regra_distancia_corte"
PEDRA_NAMES = ("Quartzo", "Ágata", "Ametista", "Topázio")
OUTPUT_COLUMNS = [
    "pedra_atual",
    "dist_corte_inferior",
    "probabilidade_queda",
    "sinal_de_atencao",
    "threshold",
    "leitura",
    "modelo",
    "aviso",
]


# ---------------------------------------------------------------------------
# Parâmetros e cálculo da regra (numpy/pandas puro)
# ---------------------------------------------------------------------------


@dataclass
class RuleParams:
    """Tudo o que a regra precisa para pontuar.

    ``probabilidade = 1 / (1 + exp(-(intercept + coef * dist_corte_inferior)))``; o sinal
    de atenção acende quando a probabilidade é >= ``threshold``.
    """

    intercept: float
    coef: float
    threshold: float
    cuts: tuple[float, ...] = (6.0, 7.0, 8.0)
    train_window: str = ""
    threshold_window: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cuts = tuple(sorted(float(c) for c in self.cuts))
        for name in ("intercept", "coef", "threshold"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} precisa ser um número finito")
            setattr(self, name, value)
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold precisa estar entre 0 e 1")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["cuts"] = list(self.cuts)
        return out

    @property
    def distance_for_threshold(self) -> float:
        """Distância ao corte em que a probabilidade cruza o threshold (se coef != 0)."""
        if self.coef == 0:
            return float("nan")
        logit = math.log(self.threshold / (1 - self.threshold))
        return (logit - self.intercept) / self.coef


def pedra_index(inde: np.ndarray, cuts: tuple[float, ...]) -> np.ndarray:
    """Índice da Pedra pelo INDE (0 = Quartzo ... 3 = Topázio), como em ``data.pedra_from_inde``."""
    return np.searchsorted(np.asarray(cuts, dtype=float), inde, side="right")


def rule_distance(inde: np.ndarray, cuts: tuple[float, ...]) -> np.ndarray:
    """INDE menos o corte de baixo da Pedra atual (igual a ``features.lower_cut_distance``)."""
    inde = np.asarray(inde, dtype=float)
    cuts_arr = np.asarray(cuts, dtype=float)
    idx = pedra_index(inde, cuts) - 1
    lower = np.where(idx >= 0, cuts_arr[np.clip(idx, 0, None)], np.nan)
    return inde - lower


def rule_probability(distance: np.ndarray, params: RuleParams) -> np.ndarray:
    """Probabilidade de queda de Pedra dada a distância ao corte."""
    z = params.intercept + params.coef * np.asarray(distance, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


def scope_errors(records: list[Mapping[str, Any]], params: RuleParams) -> list[str]:
    """Regra de negócio além do esquema: a regra só vale para quem pode cair de Pedra.

    INDE abaixo do primeiro corte é Quartzo: não existe Pedra inferior, então o aluno fica
    fora do escopo (também ficou fora da população de treino).
    """
    errors = []
    low = params.cuts[0]
    for i, rec in enumerate(records):
        v = rec.get("inde") if isinstance(rec, Mapping) else None
        if isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) \
                and 0 <= v < low:
            errors.append(
                f"registro {i}: inde={v} é Quartzo (abaixo de {low}); não existe Pedra "
                "inferior, então o aluno fica fora do escopo do modelo"
            )
    return errors


def _record_index(error: str) -> int:
    """Ordena os erros pelo número do registro ("registro 3: ..."), mantendo os demais antes."""
    head = error.split(":", 1)[0]
    if head.startswith("registro "):
        try:
            return int(head.removeprefix("registro "))
        except ValueError:
            pass
    return -1


def _reading(prob: float, alert: bool, pedra: str, dist: float) -> str:
    base = f"{pedra}, {dist:.2f} ponto(s) acima do corte de baixo da faixa"
    if alert:
        return f"{base}. Risco de queda acima do limite de atenção ({prob:.0%})."
    return f"{base}. Risco de queda abaixo do limite de atenção ({prob:.0%})."


def score_records(
    records: list[Mapping[str, Any]] | Mapping[str, Any] | pd.DataFrame,
    params: RuleParams,
    schema: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Valida a entrada e devolve uma linha interpretável por registro.

    Raises:
        InputValidationError: entrada fora do esquema ou fora do escopo (Quartzo).
    """
    if isinstance(records, pd.DataFrame):
        records = records.to_dict(orient="records")
    if isinstance(records, Mapping):
        records = [records]
    errors: list[str] = []
    try:
        X = validate_input(records, schema)
    except InputValidationError as exc:
        errors.extend(exc.errors)
    errors.extend(scope_errors(records if isinstance(records, list) else [], params))
    if errors:
        raise InputValidationError(sorted(errors, key=_record_index))
    inde = X["inde"].to_numpy(dtype=float)
    dist = rule_distance(inde, params.cuts)
    prob = rule_probability(dist, params)
    idx = pedra_index(inde, params.cuts)
    alert = prob >= params.threshold
    pedras = [PEDRA_NAMES[i] for i in idx]
    return pd.DataFrame(
        {
            "pedra_atual": pedras,
            "dist_corte_inferior": np.round(dist, 4),
            "probabilidade_queda": np.round(prob, 4),
            "sinal_de_atencao": alert.astype(bool),
            "threshold": round(params.threshold, 4),
            "leitura": [
                _reading(p, a, pe, d) for p, a, pe, d in zip(prob, alert, pedras, dist, strict=True)
            ],
            "modelo": RULE_NAME,
            "aviso": DISCLAIMER,
        },
        columns=OUTPUT_COLUMNS,
    )


class DistanceRuleModel(_PythonModelBase):
    """Modelo pyfunc servido no endpoint.

    Uma entrada inválida vira ``MlflowException`` com ``INVALID_PARAMETER_VALUE``, que o
    Model Serving devolve como HTTP 400 com a lista de erros (e não como erro 500).
    """

    def __init__(self, params: RuleParams, schema: Mapping[str, Mapping[str, Any]]):
        self.params = params
        self.schema = {k: dict(v) for k, v in schema.items()}

    def predict(self, context, model_input, params=None):  # noqa: D401 (assinatura do MLflow)
        try:
            return score_records(model_input, self.params, self.schema)
        except InputValidationError as exc:
            try:
                from mlflow.exceptions import MlflowException
                from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE
            except ImportError:  # pragma: no cover
                raise
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc


# ---------------------------------------------------------------------------
# Ajuste da regra (mesmo protocolo do notebook 02, com scikit-learn)
# ---------------------------------------------------------------------------


@dataclass
class RuleFit:
    params: RuleParams
    metrics: dict[str, dict[str, float]]  # etapa -> métricas (validacao, teste)
    reference: pd.DataFrame  # agregados de referência para o monitoramento


def fit_rule(gold: pd.DataFrame, cfg: dict[str, Any]) -> RuleFit:
    """Ajusta a regra como no ``baseline_dist_corte`` do notebook 02.

    1. Ajusta em 2022->23 e escolhe o threshold na validação 2023->24 (recall >= alvo).
    2. Reajusta em 2022->24 (treino + validação), mantém o threshold e avalia no teste
       2024->25. Os parâmetros servidos são os do passo 2, como no teste do notebook 02.
    """
    from src.evaluate import classification_metrics, threshold_for_recall
    from src.features import TARGET
    from src.train import make_baseline, prepare_features, split_frames

    frames = split_frames(gold)
    tr, va, te = frames["treino"], frames["validacao"], frames["teste"]
    trva = pd.concat([tr, va], ignore_index=True)
    target_recall = float(cfg["training"]["threshold"]["target_recall"])

    def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        return prepare_features(df, cfg)[[RULE_FEATURE]], df[TARGET].astype(int)

    X_tr, y_tr = xy(tr)
    X_va, y_va = xy(va)
    X_trva, y_trva = xy(trva)
    X_te, y_te = xy(te)

    first = make_baseline(RULE_FEATURE).fit(X_tr, y_tr)
    s_va = first.predict_proba(X_va)[:, 1]
    threshold = threshold_for_recall(y_va, s_va, target_recall)
    final = make_baseline(RULE_FEATURE).fit(X_trva, y_trva)
    s_te = final.predict_proba(X_te)[:, 1]

    clf = final.named_steps["clf"]
    params = RuleParams(
        intercept=float(clf.intercept_[0]),
        coef=float(clf.coef_[0][0]),
        threshold=threshold,
        cuts=tuple(float(c) for c in cfg["data"]["pedra_cuts"]),
        train_window="2022->23 + 2023->24",
        threshold_window=f"2023->24 (recall >= {target_recall:.2f})",
    )
    metrics = {
        "validacao": classification_metrics(y_va, s_va, threshold, reference_rate=y_tr.mean()),
        "teste": classification_metrics(y_te, s_te, threshold, reference_rate=y_trva.mean()),
    }
    # sanidade: a regra com os quatro números reproduz o scikit-learn
    mine = rule_probability(X_te[RULE_FEATURE].fillna(X_trva[RULE_FEATURE].median()), params)
    if not np.allclose(mine, s_te, atol=1e-9):
        raise AssertionError("A regra não reproduz a regressão logística ajustada")

    reference = pd.DataFrame(
        {
            "inde": pd.to_numeric(trva["inde"], errors="coerce").to_numpy(dtype=float),
            "fase": pd.to_numeric(trva["fase"], errors="coerce").to_numpy(dtype=float),
            RULE_FEATURE: X_trva[RULE_FEATURE].to_numpy(dtype=float),
            "probabilidade_queda": final.predict_proba(X_trva)[:, 1],
        }
    )
    return RuleFit(params=params, metrics=metrics, reference=reference)


# ---------------------------------------------------------------------------
# MLflow: log, assinatura e registro no Unity Catalog
# ---------------------------------------------------------------------------


def input_example(schema: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Exemplo sintético de entrada (não é nenhum aluno real)."""
    row = {}
    for col, spec in schema.items():
        row[col] = int(spec.get("example", 2)) if spec.get("type") == "int" else float(
            spec.get("example", 7.3)
        )
    return validate_input([row], schema)


def rule_signature(params: RuleParams, schema: Mapping[str, Mapping[str, Any]]):
    """Assinatura MLflow com entrada do ``input_schema`` e a saída de ``score_records``."""
    from mlflow.models import infer_signature

    example = input_example(schema)
    return infer_signature(example, score_records(example, params, schema))


def pip_requirements() -> list[str]:
    """Dependências mínimas do modelo servido, nas versões do ambiente que o registrou."""
    import cloudpickle
    import mlflow

    return [
        f"mlflow=={mlflow.__version__}",
        f"cloudpickle=={cloudpickle.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
    ]


def log_rule_model(
    fit: RuleFit,
    schema: Mapping[str, Mapping[str, Any]],
    tags: Mapping[str, str] | None = None,
    run_name: str = "03_regra_dist_corte_servida",
) -> dict[str, str]:
    """Loga a regra num run do MLflow (parâmetros, métricas e modelo pyfunc).

    Returns:
        ``{"run_id", "model_uri"}``.
    """
    import inspect

    import mlflow

    from src.config import REPO_ROOT

    params = fit.params
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                **(tags or {}),
                "etapa": "03_registro_e_deploy",
                "modelo": RULE_NAME,
                "papel": "servido",
                "quality_gate": "referencia_vencedora",
            }
        )
        mlflow.log_params(
            {
                "intercept": params.intercept,
                "coef_dist_corte_inferior": params.coef,
                "threshold": params.threshold,
                "cortes_pedra": ",".join(str(c) for c in params.cuts),
                "janela_treino": params.train_window,
                "janela_threshold": params.threshold_window,
                "dist_no_threshold": round(params.distance_for_threshold, 4),
            }
        )
        for stage, prefix in (("validacao", "val"), ("teste", "test")):
            mlflow.log_metrics(
                {
                    f"{prefix}_{k}": float(v)
                    for k, v in fit.metrics[stage].items()
                    if v is not None and np.isfinite(v)
                }
            )
        mlflow.log_dict(params.to_dict(), "regra_parametros.json")
        mlflow.log_dict({k: dict(v) for k, v in schema.items()}, "input_schema.json")

        kwargs: dict[str, Any] = {
            "python_model": DistanceRuleModel(params, schema),
            "signature": rule_signature(params, schema),
            "input_example": input_example(schema),
            "code_paths": [str(REPO_ROOT / "src")],
            "pip_requirements": pip_requirements(),
            "metadata": {
                "threshold": params.threshold,
                "saida": "probabilidade_queda e sinal_de_atencao por registro",
            },
        }
        log_params = inspect.signature(mlflow.pyfunc.log_model).parameters
        key = "name" if "name" in log_params else "artifact_path"
        info = mlflow.pyfunc.log_model(**{key: "model"}, **kwargs)
        mlflow.set_tag("model_uri", info.model_uri)
        return {"run_id": run.info.run_id, "model_uri": info.model_uri}


def find_version(client, model_name: str, run_id: str):
    """Versão já registrada a partir deste run (para o notebook poder rodar de novo)."""
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:  # modelo ainda não existe
        return None
    matches = [v for v in versions if getattr(v, "run_id", None) == run_id]
    return max(matches, key=lambda v: int(v.version)) if matches else None


def register_version(
    client,
    model_name: str,
    model_uri: str,
    run_id: str,
    tags: Mapping[str, str],
    description: str = "",
    register: Callable[[str, str], Any] | None = None,
):
    """Registra ``model_uri`` em ``model_name`` (uma vez por run) e grava tags e descrição."""
    version = find_version(client, model_name, run_id)
    if version is None:
        if register is None:
            import mlflow

            register = mlflow.register_model
        version = register(model_uri, model_name)
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version.version, key, str(value))
    if description:
        client.update_model_version(model_name, version.version, description=description)
    return version


# ---------------------------------------------------------------------------
# Model Serving
# ---------------------------------------------------------------------------


def served_config(cfg: dict[str, Any], model_name: str, version: str | int) -> dict[str, Any]:
    """Configuração do endpoint: uma entidade servida, a versão do alias champion."""
    serving = cfg["serving"]
    return {
        "served_entities": [
            {
                "entity_name": model_name,
                "entity_version": str(version),
                "workload_size": serving.get("workload_size", "Small"),
                "scale_to_zero_enabled": bool(serving.get("scale_to_zero_enabled", True)),
            }
        ]
    }


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def served_versions(endpoint: Any) -> list[tuple[str, str]]:
    """(modelo, versão) servidos hoje pelo endpoint."""
    config = _get(endpoint, "config") or {}
    entities = _get(config, "served_entities") or _get(config, "served_models") or []
    out = []
    for e in entities:
        name = _get(e, "entity_name") or _get(e, "model_name")
        version = _get(e, "entity_version") or _get(e, "model_version")
        out.append((str(name), str(version)))
    return out


def deploy_endpoint(deploy_client, name: str, config: dict[str, Any]) -> str:
    """Cria o endpoint ou atualiza a versão servida.

    Returns:
        ``"criado"``, ``"atualizado"`` ou ``"sem_mudanca"``.
    """
    try:
        current = deploy_client.get_endpoint(name)
    except Exception:
        current = None
    if current is None:
        deploy_client.create_endpoint(name=name, config=config)
        return "criado"
    wanted = [
        (str(e["entity_name"]), str(e["entity_version"])) for e in config["served_entities"]
    ]
    if served_versions(current) == wanted:
        return "sem_mudanca"
    if hasattr(deploy_client, "update_endpoint_config"):
        deploy_client.update_endpoint_config(endpoint=name, config=config)
    else:  # MLflow mais antigo
        deploy_client.update_endpoint(endpoint=name, config=config)
    return "atualizado"


def endpoint_state(endpoint: Any) -> tuple[str, str]:
    """(ready, config_update) do endpoint, ex.: ("READY", "NOT_UPDATING")."""
    state = _get(endpoint, "state") or {}
    return str(_get(state, "ready", "")), str(_get(state, "config_update", ""))


def wait_until_ready(
    deploy_client,
    name: str,
    timeout_s: float = 1800,
    poll_s: float = 30,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> Any:
    """Espera o endpoint ficar READY e sem atualização em andamento.

    Raises:
        RuntimeError: se a atualização falhar.
        TimeoutError: se passar de ``timeout_s``.
    """
    waited = 0.0
    while True:
        endpoint = deploy_client.get_endpoint(name)
        ready, update = endpoint_state(endpoint)
        if update.upper().startswith("UPDATE_FAILED"):
            raise RuntimeError(f"Atualização do endpoint {name} falhou ({update})")
        if ready.upper() == "READY" and update.upper() in {"NOT_UPDATING", ""}:
            log(f"Endpoint {name}: READY")
            return endpoint
        if waited >= timeout_s:
            raise TimeoutError(f"Endpoint {name} não ficou READY em {timeout_s:.0f}s")
        log(f"Endpoint {name}: {ready or '?'} / {update or '?'} (aguardando)")
        sleep(poll_s)
        waited += poll_s
