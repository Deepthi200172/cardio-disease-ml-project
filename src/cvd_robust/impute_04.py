from __future__ import annotations

from typing import Dict, Any
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


def make_imputer(cfg: Dict[str, Any]):
    name = (cfg.get("name") or "simple").lower()
    if name == "simple":
        strategy = cfg.get("strategy", "median")
        add_indicator = bool(cfg.get("add_indicator", False))
        return SimpleImputer(strategy=strategy, add_indicator=add_indicator)
    if name == "knn":
        n_neighbors = int(cfg.get("n_neighbors", 7))
        weights = cfg.get("weights", "distance")
        return KNNImputer(n_neighbors=n_neighbors, weights=weights)
    if name == "iterative":
        max_iter = int(cfg.get("max_iter", 15))
        random_state = cfg.get("random_state", 0)
        return IterativeImputer(max_iter=max_iter, random_state=random_state, sample_posterior=False)
    raise ValueError(f"Unknown imputer: {name}")
