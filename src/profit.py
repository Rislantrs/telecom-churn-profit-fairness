"""Profit-driven decision rules, Verbraken EMP, and policy baselines (Layer 2, Eqs. 3-5)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score


def expected_profit(
    p_hat: np.ndarray,
    clv: np.ndarray,
    c_inc: np.ndarray,
    c_contact: float,
    gamma: float,
    delta: float,
) -> np.ndarray:
    """Individual expected net retention profit E[pi_i] (Eq. 3)."""
    return p_hat * gamma * (clv - c_inc) - (1.0 - p_hat) * delta * c_inc - c_contact


def realized_profit(
    y_true: np.ndarray,
    action: np.ndarray,
    clv: np.ndarray,
    c_inc: np.ndarray,
    c_contact: float,
    gamma: float,
    delta: float,
) -> np.ndarray:
    """Realized per-customer net retention profit under binary action vector a_i (Eq. 5)."""
    y_f = y_true.astype(np.float64)
    a_f = action.astype(np.float64)
    return a_f * (y_f * gamma * (clv - c_inc) - (1.0 - y_f) * delta * c_inc - c_contact)


def compute_verbraken_emp(
    y_true: np.ndarray,
    scores: np.ndarray,
    clv: np.ndarray,
    c_inc: np.ndarray,
    c_contact: float,
    beta_a: float = 6.0,
    beta_b: float = 14.0,
    delta: float = 1.0,
) -> float:
    """Integrate EMP over gamma ~ Beta(a, b) using 20-point Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(20)
    gammas = 0.5 * (nodes + 1.0)
    w_scaled = 0.5 * weights
    pdf_vals = stats.beta.pdf(gammas, beta_a, beta_b)

    order = np.argsort(-scores)
    y_ord = y_true[order].astype(np.float64)
    clv_ord = clv[order]
    cinc_ord = c_inc[order]
    n = len(y_ord)

    emp_val = 0.0
    for g, wg, pdf_g in zip(gammas, w_scaled, pdf_vals):
        per_cust = y_ord * g * (clv_ord - cinc_ord) - (1.0 - y_ord) * delta * cinc_ord - c_contact
        cum_prof = np.cumsum(per_cust) / n
        max_prof = max(0.0, float(cum_prof.max()))
        emp_val += wg * pdf_g * max_prof
    return float(emp_val)


def eval_policy(
    y_true: np.ndarray,
    action: np.ndarray,
    clv: np.ndarray,
    c_inc: np.ndarray,
    c_contact: float,
    gamma: float,
    delta: float,
) -> Dict[str, float]:
    """Compute mean realized profit, ROI percentage, targeting rate, F1, precision, and recall."""
    prof = realized_profit(y_true, action, clv, c_inc, c_contact, gamma, delta)
    y_f = y_true.astype(np.float64)
    a_f = action.astype(np.float64)
    spend = float(np.sum(a_f * (c_contact + (y_f * gamma + (1.0 - y_f) * delta) * c_inc)))
    roi = (float(prof.sum()) / spend * 100.0) if spend > 1e-6 else 0.0
    return {
        "mean_profit": float(prof.mean()),
        "roi_pct": roi,
        "sel_rate": float(a_f.mean()),
        "f1": float(f1_score(y_true, action, zero_division=0)),
        "precision": float(precision_score(y_true, action, zero_division=0)),
        "recall": float(recall_score(y_true, action, zero_division=0)),
    }


def tune_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        f1 = f1_score(y_val, (p_val >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def tune_uniform_profit_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    clv_val: np.ndarray,
    cinc_val: np.ndarray,
    c_contact: float,
    gamma: float,
    delta: float,
) -> float:
    best_t, best_p = 0.5, -1e18
    for t in np.linspace(0.05, 0.90, 86):
        mp = float(
            realized_profit(
                y_val, (p_val >= t).astype(int), clv_val, cinc_val, c_contact, gamma, delta
            ).mean()
        )
        if mp > best_p:
            best_p, best_t = mp, float(t)
    return best_t


def topk_threshold_by_rate(scores: np.ndarray, target_rate: float) -> np.ndarray:
    """Select the top-k fraction of highest-scoring customers under a fixed capacity quota."""
    n = len(scores)
    k = max(0, min(n, int(round(target_rate * n))))
    act = np.zeros(n, dtype=np.int32)
    if k > 0:
        idx = np.argsort(-scores)[:k]
        act[idx] = 1
    return act
