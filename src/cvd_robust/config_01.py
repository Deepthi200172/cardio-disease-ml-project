from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


def project_root() -> Path:
    # src/cvd_robust/config_01.py -> project root
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update base with other (returns a new dict)."""
    out = dict(base)
    for k, v in (other or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_inherited(cfg_path: str | Path) -> Dict[str, Any]:
    cfg = load_yaml(cfg_path)
    inherits = cfg.get("inherits")
    if inherits:
        base = load_yaml(inherits)
        cfg = deep_update(base, {k: v for k, v in cfg.items() if k != "inherits"})
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    # Create commonly used directories
    pr = project_root()
    paths = [
        cfg.get("data", {}).get("raw_path", "data/raw/cardio_train.csv"),
        cfg.get("data", {}).get("processed_path", "data/processed/cardio_clean.csv"),
        cfg.get("data", {}).get("splits_dir", "data/splits"),
        "artifacts/results",
        "artifacts/models",
    ]
    for p in paths:
        pp = pr / p
        if pp.suffix:  # file path
            pp.parent.mkdir(parents=True, exist_ok=True)
        else:
            pp.mkdir(parents=True, exist_ok=True)
