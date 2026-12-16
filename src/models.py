"""Classifier training routines for the six tabular models (Section 2.3)."""

from __future__ import annotations

import time
from typing import Any, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .config import ExperimentConfig


def train_model(
    model_name: str,
    X_tr_tree: Any,
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    X_es_tree: Any,
    y_es: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
) -> Tuple[Any, bool, float]:
    """Train a classifier and return (fitted_model, uses_scaled_inputs, elapsed_seconds)."""
    t0 = time.perf_counter()

    if model_name == "LogisticRegression":
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(X_tr_scaled, y_tr)
        return model, True, time.perf_counter() - t0

    if model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=80 if cfg.smoke_test else 250,
            max_depth=16,
            min_samples_leaf=8,
            n_jobs=-1,
            random_state=seed,
        ).fit(X_tr_tree, y_tr)
        return model, False, time.perf_counter() - t0

    if model_name == "MLP":
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            batch_size=min(256, max(32, len(y_tr) // 10)),
            max_iter=20 if cfg.smoke_test else 300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=seed,
        ).fit(X_tr_scaled, y_tr)
        return model, True, time.perf_counter() - t0

    if model_name == "LightGBM":
        model = lgb.LGBMClassifier(
            n_estimators=150 if cfg.smoke_test else 1000,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr_tree,
            y_tr,
            eval_set=[(X_es_tree, y_es)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        return model, False, time.perf_counter() - t0

    if model_name == "XGBoost":
        model = xgb.XGBClassifier(
            n_estimators=150 if cfg.smoke_test else 1000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=40,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_tr_tree, y_tr, eval_set=[(X_es_tree, y_es)], verbose=False)
        return model, False, time.perf_counter() - t0

    if model_name == "CatBoost":
        model = CatBoostClassifier(
            iterations=150 if cfg.smoke_test else 1000,
            learning_rate=0.04,
            depth=6,
            eval_metric="Logloss",
            random_seed=seed,
            thread_count=-1,
            verbose=0,
        )
        model.fit(X_tr_tree, y_tr, eval_set=(X_es_tree, y_es), early_stopping_rounds=40, verbose=False)
        return model, False, time.perf_counter() - t0

    raise ValueError(f"Unsupported classifier: {model_name}")
