"""Métricas, threshold, calibração, análise de erros e quality gate (Requisitos 3 e 6).

Tudo aqui é pandas/numpy/scikit-learn puro, sem Spark nem MLflow, para rodar no CI.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PEDRA_NAMES = {0: "Quartzo", 1: "Ágata", 2: "Ametista", 3: "Topázio"}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    reference_rate: float | None = None,
) -> dict[str, float]:
    """Métricas de classificação binária a partir da probabilidade da classe positiva.

    Args:
        y_true: alvo (0/1).
        y_score: probabilidade prevista da classe positiva.
        threshold: corte para virar alerta. A escolha precisa ser justificada pelo custo de
            falsos positivos e negativos (ver ``threshold_for_recall``).
        reference_rate: taxa de positivos usada como previsão constante de referência no
            ``brier_skill`` (normalmente a taxa do treino). Se omitida, usa a do próprio y.

    Returns:
        precision, recall, f1, threshold, taxa_alerta (fração de alunos sinalizados),
        tp/fp/fn/tn, n, prevalencia, brier, brier_skill e, se houver as duas classes,
        roc_auc e pr_auc.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prevalence = float(y_true.mean()) if len(y_true) else float("nan")
    ref = prevalence if reference_rate is None else float(reference_rate)
    brier = float(brier_score_loss(y_true, y_score)) if len(y_true) else float("nan")
    brier_ref = float(np.mean((y_true - ref) ** 2)) if len(y_true) else float("nan")
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "taxa_alerta": float(y_pred.mean()) if len(y_pred) else float("nan"),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "n": float(len(y_true)),
        "prevalencia": prevalence,
        "brier": brier,
        "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else float("nan"),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
    return metrics


def threshold_for_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float) -> float:
    """Maior threshold cujo recall ainda é >= ``target_recall``.

    Entre os thresholds que atingem o recall desejado, o maior é o que gera menos alertas
    (menos falsos positivos). Se nenhum atingir, devolve o menor score (todos sinalizados).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall deve estar em (0, 1]")
    if y_true.sum() == 0:
        raise ValueError("Sem positivos: não dá para escolher threshold por recall")
    _, recall, thresholds = precision_recall_curve(y_true, y_score)
    # recall[i] corresponde a thresholds[i]; o recall cai quando o threshold sobe
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return float(np.min(y_score))
    return float(thresholds[ok].max())


# ---------------------------------------------------------------------------
# Calibração e análise de erros (só agregados, nunca linha a linha)
# ---------------------------------------------------------------------------


def calibration_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Calibração por faixas de score (quantis): score médio x taxa observada."""
    df = pd.DataFrame({"y": np.asarray(y_true).astype(int), "p": np.asarray(y_score, float)})
    q = max(min(n_bins, df["p"].nunique()), 1)
    df["faixa"] = pd.qcut(df["p"], q=q, duplicates="drop")
    out = (
        df.groupby("faixa", observed=True)
        .agg(n=("y", "size"), score_medio=("p", "mean"), taxa_observada=("y", "mean"))
        .reset_index()
    )
    out["faixa"] = out["faixa"].astype(str)
    out["diferenca"] = out["taxa_observada"] - out["score_medio"]
    return out


def segment_labels(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Segmentos usados na análise de erros, a partir das colunas do ano t."""
    segs: dict[str, pd.Series] = {}
    if "pedra_ord" in df:
        segs["pedra_t"] = df["pedra_ord"].map(PEDRA_NAMES).fillna("sem pedra")
    if "dist_corte_inferior" in df:
        segs["dist_corte"] = pd.cut(
            df["dist_corte_inferior"],
            bins=[-np.inf, 0.25, 0.5, 1.0, np.inf],
            labels=["< 0,25", "0,25 a 0,5", "0,5 a 1,0", ">= 1,0"],
        ).astype(str)
    if "fase" in df:
        segs["fase_t"] = pd.cut(
            df["fase"], bins=[-np.inf, 2, 5, np.inf], labels=["0 a 2", "3 a 5", "6 ou mais"]
        ).astype(str)
    if "instituicao_tipo" in df:
        segs["instituicao_tipo"] = df["instituicao_tipo"].fillna("sem informação").astype(str)
    if "genero" in df:  # só análise de viés: gênero não é feature do modelo
        segs["genero"] = df["genero"].fillna("sem informação").astype(str)
    return segs


def error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    min_group_size: int = 20,
) -> pd.DataFrame:
    """Erros por segmento (agregado): n, positivos, recall, precisão, FN, FP, score médio.

    Grupos com menos de ``min_group_size`` alunos ficam com ``pequeno=True``: servem de
    pista, não de conclusão.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_score, dtype=float)
    pred = (p >= threshold).astype(int)
    base = pd.DataFrame({"y": y, "p": p, "pred": pred}, index=df.index)
    rows = []
    for seg_name, labels in segment_labels(df).items():
        for value, g in base.groupby(labels.values):
            tp = int(((g.y == 1) & (g.pred == 1)).sum())
            fp = int(((g.y == 0) & (g.pred == 1)).sum())
            fn = int(((g.y == 1) & (g.pred == 0)).sum())
            pos = int(g.y.sum())
            rows.append(
                {
                    "segmento": seg_name,
                    "valor": str(value),
                    "n": int(len(g)),
                    "positivos": pos,
                    "taxa_real": float(g.y.mean()),
                    "score_medio": float(g.p.mean()),
                    "taxa_alerta": float(g.pred.mean()),
                    "recall": float(tp / pos) if pos else float("nan"),
                    "precisao": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
                    "falsos_negativos": fn,
                    "falsos_positivos": fp,
                    "pequeno": bool(len(g) < min_group_size),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------


@dataclass
class GateResult:
    """Decisão do quality gate com a justificativa de cada critério."""

    approved: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def quality_gate(
    candidate: dict[str, float],
    baseline: dict[str, float],
    primary_metric: str,
    min_primary_metric: float,
    min_improvement_over_baseline: float = 0.0,
    secondary_constraints: dict[str, float] | None = None,
) -> GateResult:
    """Gate contra um único baseline (forma simples).

    O candidato só é aprovado se:
      1. a métrica principal atingir o mínimo absoluto;
      2. superar o baseline pelo ganho mínimo exigido;
      3. cumprir cada restrição secundária (mínimos por métrica).
    """
    if primary_metric not in candidate or primary_metric not in baseline:
        raise KeyError(f"Métrica principal '{primary_metric}' ausente nos resultados")

    cand = candidate[primary_metric]
    base = baseline[primary_metric]
    checks = {
        "min_primary_metric": cand >= min_primary_metric,
        "beats_baseline": (cand - base) >= min_improvement_over_baseline,
    }
    for metric, minimum in (secondary_constraints or {}).items():
        checks[f"min_{metric}"] = candidate.get(metric, float("-inf")) >= minimum

    return GateResult(
        approved=all(checks.values()),
        checks=checks,
        details={
            "primary_metric": primary_metric,
            "candidate": cand,
            "baseline": base,
            "improvement": cand - base,
        },
    )


def stage_gate(
    candidate: Mapping[str, float],
    baselines: Mapping[str, Mapping[str, float]],
    gate_cfg: Mapping[str, Any],
) -> GateResult:
    """Aplica o gate do config numa etapa (validação ou teste), contra vários baselines.

    Critérios (todos obrigatórios):
      - ``primary_metric`` >= ``min_primary_metric``;
      - ``primary_metric`` >= melhor baseline + ``min_improvement_over_baseline``;
      - cada métrica de ``no_worse_than_baseline`` >= melhor baseline nessa métrica;
      - cada mínimo de ``secondary_constraints``.
    """
    primary = gate_cfg["primary_metric"]
    names = list(gate_cfg.get("compare_to") or baselines.keys())
    missing = [n for n in names if n not in baselines]
    if missing:
        raise KeyError(f"Baselines ausentes nos resultados: {missing}")
    if primary not in candidate or any(primary not in baselines[n] for n in names):
        raise KeyError(f"Métrica principal '{primary}' ausente nos resultados")

    def best(metric: str) -> tuple[str, float]:
        name = max(names, key=lambda n: baselines[n].get(metric, float("-inf")))
        return name, float(baselines[name].get(metric, float("-inf")))

    min_gain = float(gate_cfg.get("min_improvement_over_baseline") or 0.0)
    min_abs = float(gate_cfg.get("min_primary_metric") or 0.0)
    cand = float(candidate[primary])
    best_name, best_val = best(primary)
    checks = {
        f"{primary}_minimo": cand >= min_abs,
        f"{primary}_supera_baselines": cand >= best_val + min_gain,
    }
    details: dict[str, Any] = {
        "primary_metric": primary,
        "candidato": cand,
        "melhor_baseline": best_name,
        "melhor_baseline_valor": best_val,
        "ganho": cand - best_val,
        "ganho_minimo": min_gain,
    }
    for metric in gate_cfg.get("no_worse_than_baseline") or []:
        b_name, b_val = best(metric)
        c_val = float(candidate.get(metric, float("-inf")))
        checks[f"{metric}_nao_perde_dos_baselines"] = c_val >= b_val
        details[f"{metric}_candidato"] = c_val
        details[f"{metric}_melhor_baseline"] = b_name
        details[f"{metric}_melhor_baseline_valor"] = b_val
    for metric, minimum in (gate_cfg.get("secondary_constraints") or {}).items():
        value = float(candidate.get(metric, float("-inf")))
        checks[f"{metric}_minimo"] = value >= float(minimum)
        details[f"{metric}_candidato"] = value
        details[f"{metric}_minimo"] = float(minimum)
    return GateResult(approved=all(checks.values()), checks=checks, details=details)


def apply_quality_gate(
    stage_results: Mapping[str, tuple[Mapping[str, float], Mapping[str, Mapping[str, float]]]],
    gate_cfg: Mapping[str, Any],
) -> GateResult:
    """Gate completo: o campeão precisa passar em todas as etapas de ``gate_cfg['stages']``.

    Args:
        stage_results: ``{etapa: (métricas do candidato, {baseline: métricas})}``.
        gate_cfg: bloco ``quality_gate`` do config.
    """
    stages: Sequence[str] = list(gate_cfg.get("stages") or stage_results.keys())
    missing = [s for s in stages if s not in stage_results]
    if missing:
        raise KeyError(f"Etapas sem resultado para o quality gate: {missing}")
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    for stage in stages:
        cand, bases = stage_results[stage]
        res = stage_gate(cand, bases, gate_cfg)
        checks.update({f"{stage}.{k}": v for k, v in res.checks.items()})
        details[stage] = {**res.details, "aprovado": res.approved}
    return GateResult(approved=all(checks.values()), checks=checks, details=details)


def gate_table(result: GateResult) -> pd.DataFrame:
    """Tabela legível do gate: etapa, critério, passou."""
    rows = []
    for key, ok in result.checks.items():
        stage, _, crit = key.partition(".")
        rows.append({"etapa": stage, "criterio": crit, "passou": bool(ok)})
    return pd.DataFrame(rows)
