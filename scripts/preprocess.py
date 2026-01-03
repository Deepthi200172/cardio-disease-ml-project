from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  

from cvd_robust.config_01 import load_inherited, ensure_dirs 
from cvd_robust.data_02 import clean_cardio_df, save_processed, make_and_save_split  


def main():
    cfg = load_inherited("configs/base.yaml")
    ensure_dirs(cfg)

    raw_path = cfg["data"]["raw_path"]
    processed_path = cfg["data"]["processed_path"]
    splits_dir = cfg["data"]["splits_dir"]
    target = cfg.get("target", "cardio")
    test_size = float(cfg.get("split", {}).get("test_size", 0.2))
    seed = int(cfg.get("seed", 0))

    df = clean_cardio_df(raw_path)
    save_processed(df, processed_path)
    make_and_save_split(df, target_col=target, splits_dir=splits_dir, test_size=test_size, seed=seed)

    print(f"Saved processed: {processed_path}")
    print(f"Saved split: {splits_dir}/split.joblib")


if __name__ == "__main__":
    main()
