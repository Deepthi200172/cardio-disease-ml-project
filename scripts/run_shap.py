from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cvd_robust.config_01 import load_inherited, ensure_dirs  
from cvd_robust.data_02 import load_split_indices, get_feature_cols  
from cvd_robust.corruptions_03 import apply_corruptions  
from cvd_robust.impute_04 import make_imputer  
from cvd_robust.models_05 import make_model  


def needs_scaler(model_name: str) -> bool:
    return model_name in {"logreg", "knn", "svm", "mlp"}


def topk_jaccard(a: List[str], b: List[str], k: int = 10) -> float:
    A = set(a[:k])
    B = set(b[:k])
    return len(A & B) / max(1, len(A | B))


def spearman_rank(rank_a: Dict[str, int], rank_b: Dict[str, int]) -> float:
    common = sorted(set(rank_a) & set(rank_b))
    if len(common) < 2:
        return float("nan")
    ar = np.array([rank_a[f] for f in common], dtype=float)
    br = np.array([rank_b[f] for f in common], dtype=float)
    # z-score
    ar = (ar - ar.mean()) / (ar.std() + 1e-12)
    br = (br - br.mean()) / (br.std() + 1e-12)
    return float((ar * br).mean())


def load_setting_json(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def build_cfg_from_setting(setting: dict, fallback_cfg_path: str) -> dict:
    cfg_path = setting.get("config_path") or fallback_cfg_path
    cfg = load_inherited(cfg_path)
    ensure_dirs(cfg)

    # Deep copy
    cfg = json.loads(json.dumps(cfg))

    # Apply corruption overrides (missing/noise)
    cfg.setdefault("corruption", {}).setdefault("missing", {})
    cfg.setdefault("corruption", {}).setdefault("noise", {})
    over = setting.get("corruption_overrides", {})
    if isinstance(over, dict):
        if isinstance(over.get("missing"), dict):
            cfg["corruption"]["missing"].update(over["missing"])
        if isinstance(over.get("noise"), dict):
            cfg["corruption"]["noise"].update(over["noise"])

    # Resolve single model/imputer
    cfg["model_resolved"] = {"name": setting["model"]}
    cfg["imputation_resolved"] = setting.get(
        "imputation", {"name": "simple", "strategy": "median", "add_indicator": True}
    )

    # Seed
    if "seed" in setting:
        cfg["seed"] = int(setting["seed"])

    return cfg


def fit_pipeline(df: pd.DataFrame, cfg: dict) -> Tuple[Pipeline, List[str], pd.DataFrame, pd.DataFrame, np.ndarray]:
    seed = int(cfg.get("seed", 0))
    target = cfg.get("target", "cardio")
    features = get_feature_cols(cfg, df)

    train_idx, test_idx = load_split_indices(cfg["data"]["splits_dir"])
    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()

    X_train = df_train[features].copy()
    y_train = df_train[target].values

    X_test = df_test[features].copy()
    y_test = df_test[target].values

    # Consistent with our design: TRAIN clean, TEST corrupted
    X_train_c = X_train
    X_test_c = apply_corruptions(X_test, cfg, seed=seed + 999)

    model_cfg = cfg.get("model_resolved", {})
    model_name = (model_cfg.get("name") or "").lower().strip()
    imputer_cfg = cfg.get("imputation_resolved", {})

    imputer = make_imputer(imputer_cfg)
    model = make_model(model_cfg, seed=seed)

    steps = [("imputer", imputer)]
    if needs_scaler(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))

    pipe = Pipeline(steps=steps)
    pipe.fit(X_train_c, y_train)

    return pipe, features, X_train_c, X_test_c, y_test


def compute_shap(
    pipe: Pipeline,
    model_name: str,
    features: List[str],
    X_test_c: pd.DataFrame,
    seed: int,
    sample_n: int,
    background_n: int,
    nsamples: int,
) -> Tuple[List[str], np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Returns:
      feature_names, mean_abs, order, base_value, shap_vals_matrix
    shap_vals_matrix is per-sample SHAP values (n_explain x n_features) for force_plot.
    """

    # Sample test rows for explanation
    Xs = X_test_c
    if len(Xs) > sample_n:
        Xs = Xs.sample(sample_n, random_state=seed).reset_index(drop=True)
    else:
        Xs = Xs.reset_index(drop=True)

    # Background (sample from X_test_c for simplicity & reproducibility)
    bg = X_test_c
    if len(bg) > background_n:
        bg = bg.sample(background_n, random_state=seed).reset_index(drop=True)
    else:
        bg = bg.reset_index(drop=True)

    # Transform to model input space
    Xs_m = pipe.named_steps["imputer"].transform(Xs)
    bg_m = pipe.named_steps["imputer"].transform(bg)

    if "scaler" in pipe.named_steps:
        Xs_m = pipe.named_steps["scaler"].transform(Xs_m)
        bg_m = pipe.named_steps["scaler"].transform(bg_m)

    feature_names = list(pipe.named_steps["imputer"].get_feature_names_out(features))

    # Explainers
    base_value: float = float("nan")

    if model_name in {"rf", "dt"}:
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        shap_vals = explainer.shap_values(Xs_m)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        base_value = float(np.array(explainer.expected_value).reshape(-1)[0])

    elif model_name == "logreg":
        explainer = shap.LinearExplainer(pipe.named_steps["model"], bg_m)
        shap_vals = explainer.shap_values(Xs_m)
        base_value = float(np.array(explainer.expected_value).reshape(-1)[0])

    elif model_name == "mlp":
        # Kernel SHAP (slow): keep background and explained points manageable
        bg_small = shap.sample(bg_m, min(background_n, bg_m.shape[0]), random_state=seed)
        Xs_small = shap.sample(Xs_m, min(sample_n, Xs_m.shape[0]), random_state=seed)

        f = lambda X: pipe.named_steps["model"].predict_proba(X)[:, 1]
        explainer = shap.KernelExplainer(f, bg_small)
        shap_vals = explainer.shap_values(Xs_small, nsamples=nsamples)

        base_value = explainer.expected_value
        if isinstance(base_value, (list, tuple, np.ndarray)):
            base_value = float(np.array(base_value).reshape(-1)[0])
        else:
            base_value = float(base_value)

        # For force_plot, align Xs_m to the actually explained subset
        Xs_m = Xs_small

    else:
        raise SystemExit("run_shap supports rf/dt/logreg/mlp only for now.")

    shap_vals = np.asarray(shap_vals)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(-mean_abs)

    return feature_names, mean_abs, order, base_value, shap_vals, Xs_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default=None, help="Path to artifacts/models/selected_setting.json")
    ap.add_argument("--config", default="configs/base.yaml", help="Fallback config yaml if setting.json lacks config_path")

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--sample", type=int, default=800, help="Max explained test samples")
    ap.add_argument("--background", type=int, default=200, help="Background rows for Kernel SHAP / LinearExplainer")
    ap.add_argument("--nsamples", type=int, default=800, help="Kernel SHAP nsamples (mlp only)")

    args = ap.parse_args()

    if not args.setting:
        raise SystemExit("Please run with --setting artifacts/models/selected_setting.json")

    setting = load_setting_json(args.setting)
    cfg = build_cfg_from_setting(setting, args.config)

    seed = int(cfg.get("seed", 0))
    mr = float(cfg.get("corruption", {}).get("missing", {}).get("rate", 0.0))
    ns = float(cfg.get("corruption", {}).get("noise", {}).get("sigma", 0.0))

    model_name = (setting["model"] or "").lower().strip()

    pr = ROOT
    results_dir = pr / "artifacts" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load processed data
    df = pd.read_csv(pr / cfg["data"]["processed_path"])

    # Fit pipeline (train clean / test corrupted)
    pipe, features, X_train_c, X_test_c, y_test = fit_pipeline(df, cfg)

    # Compute SHAP on corrupted test
    feature_names, mean_abs, order, base_value, shap_vals, X_explain = compute_shap(
        pipe=pipe,
        model_name=model_name,
        features=features,
        X_test_c=X_test_c,
        seed=seed,
        sample_n=int(args.sample),
        background_n=int(args.background),
        nsamples=int(args.nsamples),
    )

    # Save global importance CSV (with nsamples/seed in filename to avoid overwriting)
    global_df = pd.DataFrame(
        {"feature": [feature_names[i] for i in order], "mean_abs_shap": mean_abs[order]}
    )
    global_path = results_dir / f"shap_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.csv"
    global_df.to_csv(global_path, index=False)
    print(f"Saved SHAP global importance: {global_path}")

    # Save per-sample arrays for force_plot
    npy_vals = results_dir / f"shap_values_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.npy"
    npy_x = results_dir / f"shap_X_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.npy"
    json_feat = results_dir / f"shap_feature_names_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.json"
    json_base = results_dir / f"shap_base_value_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.json"

    np.save(npy_vals, shap_vals)
    np.save(npy_x, X_explain)
    json_feat.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    json_base.write_text(json.dumps({"base_value": base_value}, indent=2), encoding="utf-8")
    print(f"Saved per-sample SHAP arrays for force_plot:\n - {npy_vals}\n - {npy_x}\n - {json_feat}\n - {json_base}")

    # Compute stability vs clean (mr=0, ns=0), same model & imputation
    cfg_clean = json.loads(json.dumps(cfg))
    cfg_clean.setdefault("corruption", {}).setdefault("missing", {})["rate"] = 0.0
    cfg_clean.setdefault("corruption", {}).setdefault("noise", {})["sigma"] = 0.0

    pipe0, features0, _, X_test0, _ = fit_pipeline(df, cfg_clean)

    fn0, ma0, ord0, _, _, _ = compute_shap(
        pipe=pipe0,
        model_name=model_name,
        features=features0,
        X_test_c=X_test0,
        seed=seed,
        sample_n=int(args.sample),
        background_n=int(args.background),
        nsamples=int(args.nsamples),
    )

    ranked_clean = [fn0[i] for i in ord0]
    ranked_corrupt = [feature_names[i] for i in order]

    rank0_map = {f: i for i, f in enumerate(ranked_clean)}
    rank_map = {f: i for i, f in enumerate(ranked_corrupt)}

    jac = topk_jaccard(ranked_clean, ranked_corrupt, k=int(args.topk))
    spr = spearman_rank(rank0_map, rank_map)

    stab = pd.DataFrame(
        [{
            "model": model_name,
            "missing_rate": mr,
            "noise_sigma": ns,
            "topk": int(args.topk),
            "jaccard_topk": float(jac),
            "spearman_rank": float(spr),
        }]
    )
    stab_path = results_dir / f"shap_stability_{model_name}_mr{mr}_ns{ns}_nsample{args.nsamples}_seed{seed}.csv"
    stab.to_csv(stab_path, index=False)
    print(f"Saved SHAP stability: {stab_path}")

    print(f"Top-{args.topk} features (clean):   {ranked_clean[:int(args.topk)]}")
    print(f"Top-{args.topk} features (corrupt): {ranked_corrupt[:int(args.topk)]}")


if __name__ == "__main__":
    main()
