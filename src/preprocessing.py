"""Leakage-isolated tabular preprocessing fitted solely on Train-Fit (Section 2.2)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class LeakFreePreprocessor:
    """Fit medians, clipping quantiles, encoders, and scaling exclusively on Train-Fit."""

    def __init__(self, max_ohe: int = 12):
        self.max_ohe = max_ohe
        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.medians: Dict[str, float] = {}
        self.miss_ind_cols: List[str] = []
        self.clip_bounds: Dict[str, Tuple[float, float]] = {}
        self.ohe_levels: Dict[str, List[str]] = {}
        self.freq_maps: Dict[str, Dict[str, float]] = {}
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []

    def fit(self, X_train: pd.DataFrame) -> "LeakFreePreprocessor":
        self.num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
        self.cat_cols = [c for c in X_train.columns if c not in self.num_cols]

        for col in self.num_cols:
            s = pd.to_numeric(X_train[col], errors="coerce")
            miss_rate = float(s.isna().mean())
            if 0.005 < miss_rate < 0.995:
                self.miss_ind_cols.append(col)
            med = float(s.median()) if not np.isnan(s.median()) else 0.0
            self.medians[col] = med
            vals = s.fillna(med).values.astype(np.float64)
            if np.unique(vals).size >= 15:
                lo, hi = np.percentile(vals, [0.5, 99.5])
                if hi > lo:
                    self.clip_bounds[col] = (float(lo), float(hi))

        for col in self.cat_cols:
            s = X_train[col].fillna("MISSING").astype(str)
            vc = s.value_counts(normalize=True)
            if len(vc) <= self.max_ohe:
                self.ohe_levels[col] = sorted(vc.index.tolist())
            else:
                self.freq_maps[col] = vc.to_dict()

        Xt = self._build_df(X_train)
        self.feature_names = list(Xt.columns)
        self.scaler = StandardScaler().fit(Xt.values.astype(np.float32))
        return self

    def _build_df(self, X: pd.DataFrame) -> pd.DataFrame:
        cols: Dict[str, np.ndarray] = {}
        for col in self.num_cols:
            s = pd.to_numeric(X[col], errors="coerce")
            if col in self.miss_ind_cols:
                cols[f"{col}__isna"] = s.isna().astype(np.float32).values
            vals = s.fillna(self.medians[col]).values.astype(np.float64)
            if col in self.clip_bounds:
                lo, hi = self.clip_bounds[col]
                vals = np.clip(vals, lo, hi)
            cols[col] = vals.astype(np.float32)

        for col in self.cat_cols:
            s = X[col].fillna("MISSING").astype(str)
            if col in self.ohe_levels:
                for lvl in self.ohe_levels[col]:
                    safe_lvl = "".join(ch if ch.isalnum() else "_" for ch in lvl)[:24]
                    cols[f"{col}__{safe_lvl}"] = (s == lvl).astype(np.float32).values
            else:
                fmap = self.freq_maps[col]
                cols[f"{col}__freq"] = s.map(fmap).fillna(0.0).astype(np.float32).values
        return pd.DataFrame(cols, index=X.index)

    def transform(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        df_t = self._build_df(X)
        if list(df_t.columns) != self.feature_names:
            df_t = df_t.reindex(columns=self.feature_names, fill_value=0.0)
        X_scaled = self.scaler.transform(df_t.values.astype(np.float32))
        return df_t, X_scaled.astype(np.float32)
