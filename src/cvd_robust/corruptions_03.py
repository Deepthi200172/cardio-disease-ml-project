from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


@dataclass
class MCARMissingness:
    cols: List[str]
    rate: float
    seed: int

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        Xc = X.copy()
        n = len(Xc)
        for col in self.cols:
            if col not in Xc.columns:
                continue
            mask = rng.random(n) < self.rate
            Xc.loc[mask, col] = np.nan
        return Xc


@dataclass
class GroupMissingness:
    cols: List[str]
    base_rate: float
    group_col: str
    group_value: Any
    extra_rate: float
    seed: int

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        Xc = X.copy()
        n = len(Xc)

        base_mask = rng.random((n, len(self.cols))) < self.base_rate
        for j, col in enumerate(self.cols):
            if col in Xc.columns:
                Xc.loc[base_mask[:, j], col] = np.nan

        if self.group_col in Xc.columns:
            g = (Xc[self.group_col] == self.group_value).values
            if g.any():
                group_mask = rng.random((g.sum(), len(self.cols))) < self.extra_rate
                g_idx = np.where(g)[0]
                for j, col in enumerate(self.cols):
                    if col in Xc.columns:
                        Xc.loc[g_idx[group_mask[:, j]], col] = np.nan
        return Xc


@dataclass
class GaussianNoise:
    cols: List[str]
    sigma: float
    seed: int
    clip: Optional[Dict[str, List[float]]] = None

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        Xc = X.copy()
        for col in self.cols:
            if col not in Xc.columns:
                continue
            # Only apply to numeric columns
            vals = pd.to_numeric(Xc[col], errors="coerce")
            noise = rng.normal(0.0, self.sigma, size=len(Xc))
            Xc[col] = vals + noise
            if self.clip and col in self.clip:
                lo, hi = self.clip[col]
                Xc[col] = Xc[col].clip(lo, hi)
        return Xc


@dataclass
class RelativeNoise:
    cols: List[str]
    rel_sigma: float
    seed: int

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        Xc = X.copy()
        for col in self.cols:
            if col not in Xc.columns:
                continue
            vals = pd.to_numeric(Xc[col], errors="coerce")
            eps = rng.normal(0.0, self.rel_sigma, size=len(Xc))
            Xc[col] = vals * (1.0 + eps)
        return Xc


def apply_corruptions(X: pd.DataFrame, cfg: Dict[str, Any], seed: int) -> pd.DataFrame:
    """Apply missingness and noise as configured. Returns a copy."""
    cor = cfg.get("corruption", {}) or {}

    # missingness
    m = cor.get("missing", {}) or {}
    kind = (m.get("kind") or "none").lower()
    if kind == "mcar":
        cols = m.get("cols", [])
        rate = float(m.get("rate", 0.0))
        X = MCARMissingness(cols=cols, rate=rate, seed=seed).apply(X)
    elif kind == "group":
        X = GroupMissingness(
            cols=m.get("cols", []),
            base_rate=float(m.get("base_rate", 0.0)),
            group_col=m.get("group_col", "sex"),
            group_value=m.get("group_value", 1),
            extra_rate=float(m.get("extra_rate", 0.0)),
            seed=seed,
        ).apply(X)

    # noise
    n = cor.get("noise", {}) or {}
    nkind = (n.get("kind") or "none").lower()
    if nkind == "gaussian":
        X = GaussianNoise(
            cols=n.get("cols", []),
            sigma=float(n.get("sigma", 0.0)),
            seed=seed,
            clip=n.get("clip"),
        ).apply(X)
    elif nkind == "relative":
        X = RelativeNoise(
            cols=n.get("cols", []),
            rel_sigma=float(n.get("rel_sigma", 0.0)),
            seed=seed,
        ).apply(X)

    return X
