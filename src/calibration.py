"""Post-hoc probability calibration and calibration metrics (Layer 1, Eqs. 1-2)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .profit import compute_verbraken_emp


class CalibratorWrapper:
    """Wrapper supporting raw, Platt scaling, isotonic regression, and Beta calibration."""

    def __init__(self, method: str = "raw"):
        self.method = method
        self.model: Any = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "CalibratorWrapper":
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        yt = np.asarray(y, dtype=np.int32)
        if self.method == "raw" or len(np.unique(yt)) < 2:
            self.method = "raw"
            return self
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(
                logit(p).reshape(-1, 1), yt
            )
        elif self.method == "isotonic":
            self.model = IsotonicRegression(
                y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip"
            ).fit(p, yt)
        elif self.method == "beta":
            X_b = np.column_stack([np.log(p), -np.log(1.0 - p)])
            self.model = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500).fit(X_b, yt)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "raw" or self.model is None:
            return p
        if self.method == "platt":
            return np.clip(self.model.predict_proba(logit(p).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        if self.method == "beta":
            X_b = np.column_stack([np.log(p), -np.log(1.0 - p)])
            return np.clip(self.model.predict_proba(X_b)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.clip(self.model.predict(p), 1e-6, 1.0 - 1e-6)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute M-bin Expected Calibration Error (Eq. 2)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (
            y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        )
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def calc_predictive_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clv: Optional[np.ndarray] = None,
    c_inc: Optional[np.ndarray] = None,
    c_contact: float = 10.0,
    delta: float = 1.00,
    beta_a: float = 6.0,
    beta_b: float = 14.0,
) -> Dict[str, float]:
    """Compute discrimination, proper scoring, ECE, and optional Verbraken EMP."""
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    res = {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p)),
        "ece": compute_ece(y_true, p, n_bins=10),
    }
    if clv is not None and c_inc is not None:
        res["emp"] = compute_verbraken_emp(
            y_true, p, clv, c_inc, c_contact, beta_a=beta_a, beta_b=beta_b, delta=delta
        )
    return res
