from __future__ import annotations

from typing import Dict, Any, List, Tuple
import json
import hashlib
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .corruptions_03 import apply_corruptions
from .impute_04 import make_imputer
from .models_05 import make_model
from .evaluate_06 import compute_metrics, subgroup_report


def _hash_setting(d: Dict[str, Any]) -> str:
    s = json.dumps(d, sort_keys=True, default=str)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def expand_experiment_grid(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Expand configs into a list of concrete 'setting' dicts.
    Supports:
      - single `imputation` or multiple `imputations`
      - missing.rates (list) -> expands into missing.rate
      - noise.sigmas (list)  -> expands into noise.sigma
      - models (list)
    """
    cor = cfg.get("corruption", {}) or {}
    m = cor.get("missing", {}) or {}
    n = cor.get("noise", {}) or {}

    rates = m.get("rates")
    sigmas = n.get("sigmas")

    rate_list = rates if isinstance(rates, list) else [m.get("rate", 0.0)]
    sigma_list = sigmas if isinstance(sigmas, list) else [n.get("sigma", 0.0)]

    imputers = cfg.get("imputations")
    if imputers is None:
        imputers = [cfg.get("imputation", {"name": "simple", "strategy": "median"})]
    models = cfg.get("models", [])

    settings: List[Dict[str, Any]] = []
    for r in rate_list:
        for s in sigma_list:
            for imp in imputers:
                for model in models:
                    c = json.loads(json.dumps(cfg))  # deep-ish copy
                    c["corruption"]["missing"]["rate"] = float(r)
                    c["corruption"]["noise"]["sigma"] = float(s)
                    c["imputation_resolved"] = imp
                    c["model_resolved"] = model
                    settings.append(c)
    return settings


def _needs_scaler(model_name: str) -> bool:
    # scale for logreg/knn/svm/mlp; trees do not need scaling
    return model_name in {"logreg", "knn", "svm", "mlp"}


def run_one_setting(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 0))
    target = cfg.get("target", "cardio")

    features = cfg.get("feature_cols", None)
    if features is None:
        from .data_02 import get_feature_cols
        features = get_feature_cols(cfg, df)

    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()

    X_train = df_train[features].copy()
    y_train = df_train[target].values

    X_test = df_test[features].copy()
    y_test = df_test[target].values

    X_train_c = X_train
    X_test_c  = apply_corruptions(X_test, cfg, seed=seed + 999)

    imputer_cfg = cfg.get("imputation_resolved", cfg.get("imputation", {}))
    model_cfg = cfg.get("model_resolved", {})

    model_name = (model_cfg.get("name") or "").lower().strip()
    imputer = make_imputer(imputer_cfg)
    model = make_model(model_cfg, seed=seed)

    steps = [("imputer", imputer)]
    if _needs_scaler(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    pipe = Pipeline(steps=steps)

    pipe.fit(X_train_c, y_train)

    # probabilities
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test_c)[:, 1]
    else:
        # fallback for models without predict_proba 
        scores = pipe.decision_function(X_test_c)
        y_proba = 1 / (1 + np.exp(-scores))

    y_pred = (y_proba >= 0.5).astype(int)

    metrics = compute_metrics(y_test, y_pred, y_proba)
    subs = subgroup_report(df_test.assign(**X_test_c), y_test, y_pred, y_proba, cfg)

    row = {
        "experiment": cfg.get("experiment_name", "exp"),
        "seed": seed,
        "model": model_name,
        "imputer": (imputer_cfg.get("name") or "simple"),
        "imputer_detail": json.dumps(imputer_cfg, sort_keys=True),
        "missing_kind": (cfg.get("corruption", {}).get("missing", {}).get("kind") or "none"),
        "missing_rate": float(cfg.get("corruption", {}).get("missing", {}).get("rate", 0.0)),
        "noise_kind": (cfg.get("corruption", {}).get("noise", {}).get("kind") or "none"),
        "noise_sigma": float(cfg.get("corruption", {}).get("noise", {}).get("sigma", 0.0)),
        "setting_id": _hash_setting({
            "model": model_cfg,
            "imputer": imputer_cfg,
            "missing": cfg.get("corruption", {}).get("missing", {}),
            "noise": cfg.get("corruption", {}).get("noise", {}),
            "seed": seed,
        }),
        **metrics,
        "subgroups_json": json.dumps(subs, default=str),
    }
    return row


def run_experiment(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    settings = expand_experiment_grid(cfg)
    rows: List[Dict[str, Any]] = []
    for c in settings:
        rows.append(run_one_setting(df, train_idx, test_idx, c))
    return pd.DataFrame(rows)
