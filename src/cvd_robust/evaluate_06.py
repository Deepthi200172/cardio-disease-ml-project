from __future__ import annotations

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)


def compute_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    except Exception:
        out["roc_auc"] = float("nan")
    return out


def _bin_series(s: pd.Series, bins) -> pd.Series:
    return pd.cut(s, bins=bins, include_lowest=True)


def subgroup_report(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    cfg: Dict[str, Any],
    min_n: int = 50,
) -> Dict[str, Dict[str, float]]:
    """
    Report metrics within clinically relevant subgroups.
    This does NOT retrain any model; it only recomputes metrics on slices.
    """
    subs = cfg.get("evaluation", {}).get("subgroups", {}) or {}
    out: Dict[str, Dict[str, float]] = {}

    def add_group(mask, label: str):
        if mask.sum() < min_n:
            return
        m = compute_metrics(y_true[mask], y_pred[mask], y_proba[mask])
        out[label] = m

    # gender/sex
    if "sex" in df_test.columns:
        for v in sorted(df_test["sex"].dropna().unique()):
            mask = (df_test["sex"] == v).values
            add_group(mask, f"sex={v}")

    # age bins
    if "age" in df_test.columns and "age_bins" in subs:
        b = _bin_series(df_test["age"], subs["age_bins"])
        for cat in b.cat.categories:
            mask = (b == cat).values
            add_group(mask, f"age_bin={cat}")

    # bmi bins
    if "bmi" in df_test.columns and "bmi_bins" in subs:
        b = _bin_series(df_test["bmi"], subs["bmi_bins"])
        for cat in b.cat.categories:
            mask = (b == cat).values
            add_group(mask, f"bmi_bin={cat}")

    return out
