from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib

from .config_01 import project_root


def clean_cardio_df(raw_path: str | Path) -> pd.DataFrame:
    """Clean raw cardio dataset and add BMI."""
    p = Path(raw_path)
    if not p.is_absolute():
        p = project_root() / p

    df = pd.read_csv(p, sep=";")

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # age: days -> years
    if "age" in df.columns:
        df["age"] = df["age"] / 365.25

    # Filter implausible blood pressure readings
    if {"ap_hi", "ap_lo"}.issubset(df.columns):
        df = df[(df["ap_hi"] > 50) & (df["ap_hi"] < 260)]
        df = df[(df["ap_lo"] > 30) & (df["ap_lo"] < 200)]
        df = df[df["ap_hi"] >= df["ap_lo"]]

    # BMI
    if {"weight", "height"}.issubset(df.columns):
        h_m = (df["height"] / 100.0).replace(0, np.nan)
        df["bmi"] = df["weight"] / (h_m * h_m)

    df = df.reset_index(drop=True)
    return df


def save_processed(df: pd.DataFrame, processed_path: str | Path) -> None:
    p = Path(processed_path)
    if not p.is_absolute():
        p = project_root() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def make_and_save_split(
    df: pd.DataFrame,
    target_col: str,
    splits_dir: str | Path,
    test_size: float,
    seed: int,
) -> Path:
    p = Path(splits_dir)
    if not p.is_absolute():
        p = project_root() / p
    p.mkdir(parents=True, exist_ok=True)

    y = df[target_col].values
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y
    )
    out_path = p / "split.joblib"
    joblib.dump({"train_idx": train_idx, "test_idx": test_idx}, out_path)
    return out_path


def load_split_indices(splits_dir: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    p = Path(splits_dir)
    if not p.is_absolute():
        p = project_root() / p
    d = joblib.load(p / "split.joblib")
    return d["train_idx"], d["test_idx"]


def get_feature_cols(cfg: Dict[str, Any], df: pd.DataFrame) -> List[str]:
    feats = list(cfg.get("features", {}).get("cols", []))
    use_bmi = bool(cfg.get("features", {}).get("use_bmi", True))
    if use_bmi and "bmi" in df.columns and "bmi" not in feats:
        feats.append("bmi")
    return feats
