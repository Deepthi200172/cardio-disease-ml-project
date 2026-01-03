from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# force_plot needs shap
import shap


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_fig_dir() -> Path:
    out_dir = project_root() / "artifacts" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def read_csv_rel(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")
    return pd.read_csv(p)


def parse_imputer_detail(s: Any) -> Dict[str, Any]:
    if isinstance(s, dict):
        return s
    if not isinstance(s, str):
        return {}
    try:
        return json.loads(s)
    except Exception:
        return {}


def imputation_label(imputer_detail: Any) -> str:
    d = parse_imputer_detail(imputer_detail)
    name = str(d.get("name", "")).lower().strip()
    if name == "simple":
        strat = d.get("strategy", "median")
        ind = d.get("add_indicator", False)
        return f"simple_{strat}" + ("+ind" if ind else "")
    if name == "knn":
        k = d.get("n_neighbors", "")
        return f"knn(k={k})" if k != "" else "knn"
    if name == "iterative":
        mi = d.get("max_iter", "")
        return f"iterative(it={mi})" if mi != "" else "iterative"
    return name or "imputation"


def pick_one_imputation(df: pd.DataFrame, prefer: Optional[str]) -> str:
    labels = sorted({imputation_label(x) for x in df.get("imputer_detail", [])})
    if not labels:
        return ""
    if prefer:
        p = prefer.lower().strip()
        for lab in labels:
            if p in lab.lower():
                return lab
    for lab in labels:
        if lab.lower().startswith("iterative"):
            return lab
    return labels[0]


def save_fig(fig, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ----------------------
# Performance plots
# ----------------------
def plot_missing_sweep(
    missing_csv: str,
    out_dir: Path,
    model: str,
    metric: str,
) -> Path:
    df = read_csv_rel(missing_csv)
    df = df[df["model"].str.lower() == model.lower()].copy()
    if df.empty:
        raise ValueError(f"No rows for model={model} in {missing_csv}")

    df["imp_label"] = df["imputer_detail"].apply(imputation_label)
    df = df.sort_values(["imp_label", "missing_rate"])

    fig = plt.figure()
    ax = fig.add_subplot(111)

    # Styles to avoid lines being visually "covered" when curves overlap
    style = {
        "iterative(it=15)": dict(marker="D", linestyle="-",  linewidth=2.5, zorder=3),
        "knn(k=7)":        dict(marker="^", linestyle="-",  linewidth=2.2, zorder=2),
        "simple_median":   dict(marker="s", linestyle="--", linewidth=3.0, zorder=4),
        # make the +indicator line semi-transparent so the median line remains visible if identical
        "simple_median+ind": dict(marker="o", linestyle="-", linewidth=2.2, alpha=0.55, zorder=1),
    }

    for lab, g in df.groupby("imp_label"):
        kw = style.get(lab, dict(marker="o", linestyle="-", linewidth=2.0, zorder=2))
        ax.plot(g["missing_rate"].values, g[metric].values, label=lab, **kw)

    ax.set_title(f"Missingness robustness ({model})")
    ax.set_xlabel("Missing rate")
    ax.set_ylabel(metric)
    ax.legend()
    out_path = out_dir / f"missing_sweep_{model}_{metric}.png"
    save_fig(fig, out_path)
    return out_path


def plot_noise_sweep(
    noise_csv: str,
    out_dir: Path,
    metric: str,
    models: Optional[List[str]] = None,
) -> Path:
    df = read_csv_rel(noise_csv).copy()
    df["model"] = df["model"].astype(str)

    if models:
        keep = {m.lower() for m in models}
        df = df[df["model"].str.lower().isin(keep)]

    if df.empty:
        raise ValueError(f"No rows found in {noise_csv} after filtering")

    df = df.sort_values(["model", "noise_sigma"])

    fig = plt.figure()
    ax = fig.add_subplot(111)

    for m, g in df.groupby("model"):
        ax.plot(g["noise_sigma"].values, g[metric].values, marker="o", label=m)

    ax.set_title("Noise robustness (models)")
    ax.set_xlabel("Noise sigma")
    ax.set_ylabel(metric)
    ax.legend()
    out_path = out_dir / f"noise_sweep_models_{metric}.png"
    save_fig(fig, out_path)
    return out_path


def plot_grid_heatmap(
    grid_csv: str,
    out_dir: Path,
    model: str,
    metric: str,
    imputation_prefer: Optional[str] = None,
) -> Path:
    df = read_csv_rel(grid_csv)
    df = df[df["model"].str.lower() == model.lower()].copy()
    if df.empty:
        raise ValueError(f"No rows for model={model} in {grid_csv}")

    df["imp_label"] = df["imputer_detail"].apply(imputation_label)
    chosen = pick_one_imputation(df, imputation_prefer)
    if chosen:
        df = df[df["imp_label"] == chosen].copy()

    piv = df.pivot_table(
        index="missing_rate", columns="noise_sigma", values=metric, aggfunc="mean"
    ).sort_index().sort_index(axis=1)

    fig = plt.figure()
    ax = fig.add_subplot(111)

    im = ax.imshow(piv.values, aspect="auto", origin="lower")
    ax.set_title(f"Missing+Noise grid ({model}, {chosen or 'imputation'})")
    ax.set_xlabel("Noise sigma")
    ax.set_ylabel("Missing rate")

    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([str(x) for x in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([str(x) for x in piv.index])

    fig.colorbar(im, ax=ax, label=metric)

    out_path = out_dir / f"grid_heatmap_{model}_{metric}.png"
    save_fig(fig, out_path)
    return out_path


# ----------------------
# SHAP plots from CSV
# ----------------------
def plot_shap_global(
    shap_csv: str,
    out_dir: Path,
    topk: int = 15,
) -> Path:
    df = read_csv_rel(shap_csv)
    if not {"feature", "mean_abs_shap"}.issubset(df.columns):
        raise ValueError("SHAP csv must have columns: feature, mean_abs_shap")

    d = df.head(topk).copy()
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ax.barh(d["feature"].values[::-1], d["mean_abs_shap"].values[::-1])
    ax.set_title(f"SHAP global importance (Top {topk})")
    ax.set_xlabel("mean(|SHAP|)")
    out_path = out_dir / f"shap_global_top{topk}.png"
    save_fig(fig, out_path)
    return out_path


def parse_run_label_from_filename(p: Path) -> str:
    # Nice label from filename like "..._nsample800_seed1.csv"
    stem = p.stem
    parts = stem.split("_")
    tail = []
    for token in parts[::-1]:
        if token.startswith("seed") or token.startswith("nsample") or token.startswith("nsamples"):
            tail.append(token)
        if len(tail) >= 2:
            break
    return ", ".join(reversed(tail)) if tail else stem


def plot_shap_stability_runs(
    stability_glob: str,
    out_dir: Path,
) -> Tuple[Path, Path]:
    root = project_root()
    files = sorted(root.glob(stability_glob))
    if not files:
        raise FileNotFoundError(f"No stability files match: {root / stability_glob}")

    rows = []
    for f in files:
        df = pd.read_csv(f)
        if df.empty:
            continue
        r = df.iloc[0].to_dict()
        r["run"] = parse_run_label_from_filename(f)
        rows.append(r)

    if not rows:
        raise ValueError("No non-empty stability CSVs found")

    stab = pd.DataFrame(rows)
    if "jaccard_topk" not in stab.columns or "spearman_rank" not in stab.columns:
        raise ValueError("Stability CSV must include jaccard_topk and spearman_rank")

    stab = stab.sort_values("run")

    # Jaccard plot
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111)
    ax1.bar(stab["run"].values, stab["jaccard_topk"].values)
    ax1.set_title("Attribution stability: Top-K Jaccard (clean vs corrupted)")
    ax1.set_ylabel("Jaccard@K")
    ax1.set_xlabel("Run")
    plt.xticks(rotation=20, ha="right")
    out1 = out_dir / "shap_stability_jaccard.png"
    save_fig(fig1, out1)

    # Spearman plot
    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111)
    ax2.bar(stab["run"].values, stab["spearman_rank"].values)
    ax2.set_title("Attribution stability: Spearman rank corr (clean vs corrupted)")
    ax2.set_ylabel("Spearman")
    ax2.set_xlabel("Run")
    plt.xticks(rotation=20, ha="right")
    out2 = out_dir / "shap_stability_spearman.png"
    save_fig(fig2, out2)

    return out1, out2


# ----------------------
# Force plot (single sample) from saved arrays
# ----------------------
def _candidate_force_files(
    model: str, mr: float, ns: float, nsample: int, seed: int
) -> List[Dict[str, Path]]:
    """
    Try a few naming patterns (in case you saved with/without nsample).
    """
    root = project_root() / "artifacts" / "results"

    candidates = []

    # pattern A: with nsample and seed (recommended)
    candidates.append({
        "vals": root / f"shap_values_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.npy",
        "X": root / f"shap_X_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.npy",
        "names": root / f"shap_feature_names_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.json",
        "base": root / f"shap_base_value_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.json",
    })

    # pattern B: without nsample
    candidates.append({
        "vals": root / f"shap_values_{model}_mr{mr}_ns{ns}_seed{seed}.npy",
        "X": root / f"shap_X_{model}_mr{mr}_ns{ns}_seed{seed}.npy",
        "names": root / f"shap_feature_names_{model}_mr{mr}_ns{ns}_seed{seed}.json",
        "base": root / f"shap_base_value_{model}_mr{mr}_ns{ns}_seed{seed}.json",
    })

    return candidates


def make_force_plot_html(
    out_dir: Path,
    model: str,
    mr: float,
    ns: float,
    nsample: int,
    seed: int,
    i: int,
) -> Path:
    # find existing files
    chosen = None
    for cand in _candidate_force_files(model, mr, ns, nsample, seed):
        if cand["vals"].exists() and cand["X"].exists() and cand["names"].exists() and cand["base"].exists():
            chosen = cand
            break

    if chosen is None:
        root = project_root() / "artifacts" / "results"
        raise FileNotFoundError(
            "Force plot needs per-sample SHAP files, but none were found.\n"
            "Expected files like:\n"
            f"  {root / f'shap_values_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.npy'}\n"
            f"  {root / f'shap_X_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.npy'}\n"
            f"  {root / f'shap_feature_names_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.json'}\n"
            f"  {root / f'shap_base_value_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}.json'}\n"
            "Please re-run run_shap (the fixed version) to save these files."
        )

    shap_vals = np.load(chosen["vals"])
    X = np.load(chosen["X"])
    feature_names = json.loads(chosen["names"].read_text(encoding="utf-8"))
    base_value = json.loads(chosen["base"].read_text(encoding="utf-8"))["base_value"]

    if i < 0 or i >= shap_vals.shape[0]:
        raise ValueError(f"i={i} out of range. Available explained samples: {shap_vals.shape[0]}")

    shap.initjs()
    fp = shap.force_plot(base_value, shap_vals[i], X[i], feature_names=feature_names)

    out_html = out_dir / f"force_plot_{model}_mr{mr}_ns{ns}_nsample{nsample}_seed{seed}_i{i}.html"
    shap.save_html(str(out_html), fp)
    return out_html


def main():
    parser = argparse.ArgumentParser(description="Generate figures into artifacts/figures/ and optional force_plot HTML.")
    parser.add_argument("--metric", default="roc_auc", help="Metric column: roc_auc / f1 / recall")
    parser.add_argument("--model", default="mlp", help="Model for missing_sweep + grid heatmap")

    parser.add_argument("--missing_csv", default="artifacts/results/missing_sweep.csv")
    parser.add_argument("--noise_csv", default="artifacts/results/noise_sweep.csv")
    parser.add_argument("--grid_csv", default="artifacts/results/missing_noise_grid.csv")

    parser.add_argument("--grid_imputation", default=None, help="e.g., iterative / knn / simple_median+ind")
    parser.add_argument("--noise_models", default=None, help="Comma-separated models to keep in noise plot")

    parser.add_argument("--shap_csv", default=None, help="e.g., artifacts/results/shap_mlp_....csv")
    parser.add_argument("--topk", type=int, default=15)

    parser.add_argument("--stability_glob", default="artifacts/results/shap_stability_*.csv")

    # force plot 
    parser.add_argument("--force_plot", action="store_true", help="Generate a single-sample force_plot HTML")
    parser.add_argument("--force_i", type=int, default=0, help="Index within explained subset (not original dataset index)")
    parser.add_argument("--force_mr", type=float, default=0.4)
    parser.add_argument("--force_ns", type=float, default=2.0)
    parser.add_argument("--force_nsample", type=int, default=800, help="Should match the run_shap nsamples naming if used")
    parser.add_argument("--force_seed", type=int, default=0)
    parser.add_argument("--force_model", default="mlp")

    args = parser.parse_args()
    out_dir = ensure_fig_dir()

    noise_models = None
    if args.noise_models:
        noise_models = [x.strip() for x in args.noise_models.split(",") if x.strip()]

    saved = []

    # 1) missing sweep (model fixed)
    try:
        saved.append(plot_missing_sweep(args.missing_csv, out_dir, args.model, args.metric))
    except Exception as e:
        print(f"[WARN] missing_sweep plot skipped: {e}")

    # 2) noise sweep (multiple models)
    try:
        saved.append(plot_noise_sweep(args.noise_csv, out_dir, args.metric, noise_models))
    except Exception as e:
        print(f"[WARN] noise_sweep plot skipped: {e}")

    # 3) grid heatmap
    try:
        saved.append(plot_grid_heatmap(args.grid_csv, out_dir, args.model, args.metric, args.grid_imputation))
    except Exception as e:
        print(f"[WARN] grid heatmap skipped: {e}")

    # 4) SHAP global plot (if provided)
    if args.shap_csv:
        try:
            saved.append(plot_shap_global(args.shap_csv, out_dir, topk=args.topk))
        except Exception as e:
            print(f"[WARN] SHAP global plot skipped: {e}")
    else:
        print("[INFO] --shap_csv not provided; skipping SHAP global bar plot.")

    # 5) SHAP stability plots (glob)
    try:
        j, s = plot_shap_stability_runs(args.stability_glob, out_dir)
        saved.extend([j, s])
    except Exception as e:
        print(f"[WARN] SHAP stability plots skipped: {e}")

    # 6) Force plot (optional)
    if args.force_plot:
        try:
            out_html = make_force_plot_html(
                out_dir=out_dir,
                model=args.force_model,
                mr=args.force_mr,
                ns=args.force_ns,
                nsample=args.force_nsample,
                seed=args.force_seed,
                i=args.force_i,
            )
            saved.append(out_html)
            print(f"[OK] Saved force_plot HTML: {out_html}")
        except Exception as e:
            print(f"[WARN] force_plot generation failed: {e}")

    print("\nSaved outputs:")
    for p in saved:
        print(f" - {p}")


if __name__ == "__main__":
    main()
