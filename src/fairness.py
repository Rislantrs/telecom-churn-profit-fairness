"""Group fairness auditing, GroupThr post-processing, and Fairlearn baselines (Layer 3, Eqs. 6-8)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from .config import HAS_FAIRLEARN
from .profit import realized_profit

if HAS_FAIRLEARN:
    from fairlearn.postprocessing import ThresholdOptimizer
    from fairlearn.reductions import DemographicParity, ExponentiatedGradient


def fairness_metrics(y_true: np.ndarray, action: np.ndarray, sensitive: np.ndarray) -> Dict[str, float]:
    """Compute DPD, DPR (Eq. 6), TPR gap, and EOD (Eq. 7) across sensitive subgroups."""
    y = np.asarray(y_true, dtype=np.int32)
    a = np.asarray(action, dtype=np.int32)
    s = np.asarray(sensitive).astype(str)
    groups = sorted(pd.unique(s).tolist())
    srs, tprs, fprs = [], [], []
    for g in groups:
        mask = s == g
        if mask.sum() == 0:
            continue
        srs.append(float(a[mask].mean()))
        pos, neg = mask & (y == 1), mask & (y == 0)
        tprs.append(float(a[pos].mean()) if pos.sum() > 0 else 0.0)
        fprs.append(float(a[neg].mean()) if neg.sum() > 0 else 0.0)
    dpd = float(max(srs) - min(srs)) if srs else 0.0
    dpr = float(min(srs) / max(srs)) if (srs and max(srs) > 1e-12) else 1.0
    tpr_gap = float(max(tprs) - min(tprs)) if tprs else 0.0
    fpr_gap = float(max(fprs) - min(fprs)) if fprs else 0.0
    return {"dpd": dpd, "dpr": dpr, "tpr_gap": tpr_gap, "eod": max(tpr_gap, fpr_gap)}


def bootstrap_fairness_ci(
    y_true: np.ndarray,
    action: np.ndarray,
    sensitive: np.ndarray,
    clv: np.ndarray,
    c_inc: np.ndarray,
    c_contact: float,
    gamma: float,
    delta: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Paired customer-level bootstrap 95% CIs for profit and group fairness metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    prof_arr = realized_profit(y_true, action, clv, c_inc, c_contact, gamma, delta)
    base_fm = fairness_metrics(y_true, action, sensitive)
    vals = {"profit": [], "dpd": [], "dpr": [], "eod": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals["profit"].append(float(prof_arr[idx].mean()))
        fm = fairness_metrics(y_true[idx], action[idx], sensitive[idx])
        vals["dpd"].append(fm["dpd"])
        vals["dpr"].append(fm["dpr"])
        vals["eod"].append(fm["eod"])
    out = {
        "profit": (
            float(prof_arr.mean()),
            float(np.percentile(vals["profit"], 2.5)),
            float(np.percentile(vals["profit"], 97.5)),
        )
    }
    for k in ("dpd", "dpr", "eod"):
        out[k] = (
            float(base_fm[k]),
            float(np.percentile(vals[k], 2.5)),
            float(np.percentile(vals[k], 97.5)),
        )
    return out


class ProfitGroupAdjuster:
    """Profit-aware post-processing offsets for DP (Eq. 8) and expected-EO constraints."""

    def __init__(self, constraint: str = "dp", eps: float = 0.05, n_grid: int = 181):
        assert constraint in ("dp", "eo")
        self.constraint = constraint
        self.eps = float(eps)
        self.n_grid = n_grid
        self.offsets_: Dict[str, float] = {}

    def fit(
        self, ep_val: np.ndarray, sens_val: np.ndarray, p_hat_val: Optional[np.ndarray] = None
    ) -> "ProfitGroupAdjuster":
        ep = np.asarray(ep_val, dtype=np.float64)
        s = np.asarray(sens_val).astype(str)
        p_hat = (
            np.clip(np.asarray(p_hat_val, dtype=np.float64), 1e-4, 1.0)
            if p_hat_val is not None
            else np.ones_like(ep)
        )
        groups = sorted(pd.unique(s).tolist())
        if self.eps >= 1.0 - 1e-9:
            self.offsets_ = {g: 0.0 for g in groups}
            return self

        gdata = {}
        for g in groups:
            idx = np.where(s == g)[0]
            if self.constraint == "dp":
                score_g = ep[idx]
                order = np.argsort(-score_g)
                score_s = score_g[order]
                ep_s = ep[idx[order]]
                n_g = len(ep_s)
                cum_prof = np.concatenate([[0.0], np.cumsum(ep_s)])
                cum_rate = np.linspace(0.0, 1.0, n_g + 1) if n_g > 0 else np.array([0.0])
                r_uncon = float((ep_s > 0.0).mean()) if n_g > 0 else 0.0
            else:
                score_g = ep[idx] / p_hat[idx]
                order = np.argsort(-score_g)
                score_s = score_g[order]
                ep_s = ep[idx[order]]
                p_s = p_hat[idx[order]]
                n_g = len(ep_s)
                cum_prof = np.concatenate([[0.0], np.cumsum(ep_s)])
                denom = max(float(p_s.sum()), 1e-9)
                cum_rate = np.concatenate([[0.0], np.cumsum(p_s) / denom])
                k_un = int((ep_s > 0.0).sum())
                r_uncon = float(cum_rate[k_un]) if n_g > 0 else 0.0

            gdata[g] = {
                "score_s": score_s,
                "n_g": n_g,
                "cum_prof": cum_prof,
                "cum_rate": cum_rate,
                "r_uncon": r_uncon,
            }

        best_p, best_ks = -1e30, {}
        for r_min in np.linspace(0.0, max(0.0, 1.0 - self.eps), self.n_grid):
            r_max = min(1.0, r_min + self.eps)
            tot, cand = 0.0, {}
            for g, gd in gdata.items():
                r_opt = float(np.clip(gd["r_uncon"], r_min, r_max))
                k = int(np.searchsorted(gd["cum_rate"], r_opt, side="left"))
                k = max(0, min(gd["n_g"], k))
                if k > 0 and abs(gd["cum_rate"][k - 1] - r_opt) < abs(gd["cum_rate"][k] - r_opt):
                    k -= 1
                cand[g] = k
                tot += float(gd["cum_prof"][k])
            if tot > best_p:
                best_p, best_ks = tot, cand

        self.offsets_ = {}
        for g, gd in gdata.items():
            k, score_s, n_g = best_ks[g], gd["score_s"], gd["n_g"]
            if k <= 0:
                thr = max(0.0, float(score_s[0])) + 1e6 if n_g > 0 else 1e9
            elif k >= n_g:
                thr = min(0.0, float(score_s[-1])) - 1e6 if n_g > 0 else -1e9
            else:
                thr = 0.5 * (float(score_s[k - 1]) + float(score_s[k]))
            self.offsets_[g] = -thr
        return self

    def predict(
        self, ep: np.ndarray, sens: np.ndarray, p_hat: Optional[np.ndarray] = None
    ) -> np.ndarray:
        ep_a = np.asarray(ep, dtype=np.float64)
        s = np.asarray(sens).astype(str)
        mult = np.array([self.offsets_.get(g, 0.0) for g in s], dtype=np.float64)
        if self.constraint == "dp":
            return (ep_a + mult > 0.0).astype(np.int32)
        p_a = (
            np.clip(np.asarray(p_hat, dtype=np.float64), 1e-4, 1.0)
            if p_hat is not None
            else np.ones_like(ep_a)
        )
        return (ep_a + mult * p_a > 0.0).astype(np.int32)


class PrefitCalibratedWrap(BaseEstimator, ClassifierMixin):
    def __init__(self, model: Any, cal: Any):
        self.model = model
        self.cal = cal
        self.classes_ = np.array([0, 1])
        self._estimator_type = "classifier"

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p = self.cal.transform(self.model.predict_proba(X)[:, 1])
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


class PrefitProfitScoreWrap(BaseEstimator, ClassifierMixin):
    def __init__(self, scale: float = 100.0):
        self.scale = max(float(scale), 1.0)
        self.classes_ = np.array([0, 1])
        self._estimator_type = "classifier"

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        ep = np.asarray(X, dtype=np.float64).ravel()
        p = expit(np.clip(ep / self.scale, -20.0, 20.0))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (np.asarray(X, dtype=np.float64).ravel() > 0.0).astype(np.int32)


def run_fairlearn_to(
    model: Any,
    cal: Any,
    X_cal: Any,
    y_cal: np.ndarray,
    sens_cal: np.ndarray,
    X_te: Any,
    sens_te: np.ndarray,
    constraint: str = "demographic_parity",
    seed: int = 42,
) -> Optional[np.ndarray]:
    if not HAS_FAIRLEARN:
        return None
    try:
        opt = ThresholdOptimizer(
            estimator=PrefitCalibratedWrap(model, cal),
            constraints=constraint,
            objective="balanced_accuracy_score",
            prefit=True,
            predict_method="predict_proba",
            grid_size=200,
        )
        opt.fit(X_cal, y_cal, sensitive_features=sens_cal)
        return np.asarray(opt.predict(X_te, sensitive_features=sens_te, random_state=seed), dtype=np.int32)
    except Exception:
        return None


def run_cost_weighted_fairlearn(
    ep_cal: np.ndarray,
    ep_te: np.ndarray,
    y_cal: np.ndarray,
    clv_cal: np.ndarray,
    cinc_cal: np.ndarray,
    c_contact: float,
    sens_cal: np.ndarray,
    sens_te: np.ndarray,
    gamma: float,
    delta: float,
    seed: int = 42,
) -> Dict[str, Optional[np.ndarray]]:
    """Run ProfitScore ThresholdOptimizer and Cost-Weighted ExponentiatedGradient DP."""
    out: Dict[str, Optional[np.ndarray]] = {}
    if not HAS_FAIRLEARN:
        return out

    y_f = y_cal.astype(np.float64)
    prof_if_tgt = y_f * gamma * (clv_cal - cinc_cal) - (1.0 - y_f) * delta * cinc_cal - c_contact
    y_prof = (prof_if_tgt > 0.0).astype(np.int32)
    scale = float(np.std(ep_cal)) + 1e-6

    try:
        opt_p = ThresholdOptimizer(
            estimator=PrefitProfitScoreWrap(scale=scale),
            constraints="demographic_parity",
            objective="accuracy_score",
            prefit=True,
            predict_method="predict_proba",
            grid_size=200,
        )
        opt_p.fit(ep_cal.reshape(-1, 1), y_prof, sensitive_features=sens_cal)
        out["Fairlearn_ProfitScore_DP"] = np.asarray(
            opt_p.predict(ep_te.reshape(-1, 1), sensitive_features=sens_te, random_state=seed),
            dtype=np.int32,
        )
    except Exception:
        pass

    if len(np.unique(y_prof)) >= 2:
        sw = np.abs(prof_if_tgt) + 1e-3
        p_w = sw / sw.sum()
        n_eg = min(12_000, len(ep_cal))
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(ep_cal), size=n_eg, replace=True, p=p_w)
        X_eg_cal = np.column_stack([ep_cal[sub_idx] / scale, (ep_cal[sub_idx] > 0.0).astype(np.float64)])
        X_eg_te = np.column_stack([ep_te / scale, (ep_te > 0.0).astype(np.float64)])
        for eps_eg in (0.05,):
            try:
                eg = ExponentiatedGradient(
                    estimator=LogisticRegression(C=1.0, max_iter=300, solver="lbfgs"),
                    constraints=DemographicParity(difference_bound=eps_eg),
                    eps=eps_eg,
                    max_iter=25,
                )
                eg.fit(X_eg_cal, y_prof[sub_idx], sensitive_features=sens_cal[sub_idx])
                out[f"Fairlearn_CostEG_DP_{eps_eg:.2f}"] = np.asarray(
                    eg.predict(X_eg_te, random_state=seed), dtype=np.int32
                )
            except Exception:
                pass
    return out
