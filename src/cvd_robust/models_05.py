from __future__ import annotations

from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC


def make_model(cfg: Dict[str, Any], seed: int):
    """
    Teacher-required models:
    - logistic regression (logreg)
    - k-NN (knn)
    - decision tree (dt)
    - random forest (rf)
    - SVM (svm)
    - fully connected neural network baseline (mlp)
    """
    name = (cfg.get("name") or "").lower().strip()

    if name == "logreg":
        C = float(cfg.get("C", 1.0))
        max_iter = int(cfg.get("max_iter", 800))
        return LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")

    if name == "knn":
        n_neighbors = int(cfg.get("n_neighbors", 15))
        weights = cfg.get("weights", "distance")
        return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)

    if name == "dt":
        max_depth = cfg.get("max_depth", None)
        min_samples_leaf = int(cfg.get("min_samples_leaf", 1))
        return DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=seed
        )

    if name == "rf":
        n_estimators = int(cfg.get("n_estimators", 200))
        max_depth = cfg.get("max_depth", None)
        min_samples_leaf = int(cfg.get("min_samples_leaf", 1))
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
            n_jobs=-1,
        )
    
    if name == "svm":
        C = float(cfg.get("C", 1.0))
        return LinearSVC(C=C, dual="auto", random_state=seed)

    if name == "mlp":
        hidden_layer_sizes = tuple(cfg.get("hidden_layer_sizes", [64, 32]))
        alpha = float(cfg.get("alpha", 1e-4))
        lr_init = float(cfg.get("learning_rate_init", 1e-3))
        max_iter = int(cfg.get("max_iter", 300))
        return MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            learning_rate_init=lr_init,
            max_iter=max_iter,
            early_stopping=True,
            random_state=seed,
        )

    raise ValueError(f"Unknown model: {name}")
