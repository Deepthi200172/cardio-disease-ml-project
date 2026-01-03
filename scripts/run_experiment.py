\
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  

from cvd_robust.config_01 import load_inherited, ensure_dirs, project_root  
from cvd_robust.data_02 import load_split_indices  
from cvd_robust.experiment_07 import run_experiment  


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    args = parser.parse_args()

    cfg = load_inherited(args.config)
    ensure_dirs(cfg)

    pr = project_root()
    processed_path = pr / cfg["data"]["processed_path"]
    df = pd.read_csv(processed_path)

    train_idx, test_idx = load_split_indices(cfg["data"]["splits_dir"])

    out_df = run_experiment(df, train_idx, test_idx, cfg)

    exp_name = cfg.get("experiment_name", "experiment")
    out_path = pr / "artifacts" / "results" / f"{exp_name}.csv"
    out_df.to_csv(out_path, index=False)

    print(f"Saved results: {out_path}")


if __name__ == "__main__":
    main()
