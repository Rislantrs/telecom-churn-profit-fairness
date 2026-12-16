"""Exact TreeSHAP log-odds attributions and LIME runtime comparison (Layer 4, Section 2.5)."""

from __future__ import annotations

import time
from typing import Any, Dict

import catboost
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

from .config import HAS_LIME, ExperimentConfig

if HAS_LIME:
    from lime.lime_tabular import LimeTabularExplainer


def exact_treeshap(model_name: str, model: Any, X_df: pd.DataFrame) -> np.ndarray:
    """Compute tree_path_dependent Exact TreeSHAP contributions in raw log-odds space."""
    if model_name == "LightGBM":
        vals = np.asarray(model.predict_proba(X_df, pred_contrib=True), dtype=np.float64)
        return vals[:, :-1]
    if model_name == "XGBoost":
        dm = xgb.DMatrix(X_df)
        vals = np.asarray(model.get_booster().predict(dm, pred_contribs=True), dtype=np.float64)
        return vals[:, :-1]
    if model_name == "CatBoost":
        vals = np.asarray(
            model.get_feature_importance(data=catboost.Pool(X_df), type="ShapValues"), dtype=np.float64
        )
        return vals[:, :-1]
    raise ValueError(f"Exact TreeSHAP is restricted to GBDT engines, got {model_name}")


def run_xai_benchmark(
    gbdt_models: Dict[str, Any],
    best_gbdt_name: str,
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    p_cal_te: np.ndarray,
    ep_te: np.ndarray,
    clv_te: np.ndarray,
    cfg: ExperimentConfig,
) -> Dict[str, Any]:
    """Benchmark batch and single-row explanation latency and extract top drivers."""
    n_eval = min(cfg.xai_eval_n, len(X_te_df))
    X_eval = X_te_df.iloc[:n_eval].copy()
    n_single = min(cfg.xai_single_n, len(X_te_df))
    best_m = gbdt_models[best_gbdt_name]

    speed_rows = []
    for mname in ("CatBoost", "XGBoost", "LightGBM"):
        m = gbdt_models[mname]
        _ = m.predict_proba(X_eval.iloc[:5])
        _ = exact_treeshap(mname, m, X_eval.iloc[:5])

        pred_runs, shap_runs, sv_list = [], [], []
        for rep in range(cfg.xai_batch_repeats):
            t0 = time.perf_counter()
            _ = m.predict_proba(X_eval)
            pred_runs.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sv = exact_treeshap(mname, m, X_eval)
            shap_runs.append((time.perf_counter() - t0) * 1000.0)
            if rep < cfg.shap_stability_repeats:
                sv_list.append(sv)

        single_times = []
        for i in range(n_single):
            row_i = X_te_df.iloc[i : i + 1]
            t0 = time.perf_counter()
            _ = m.predict_proba(row_i)
            _ = exact_treeshap(mname, m, row_i)
            single_times.append((time.perf_counter() - t0) * 1000.0)

        p_med = float(np.median(pred_runs))
        s_med = float(np.median(shap_runs))
        tot_med = p_med + s_med
        per_1k = tot_med * (1000.0 / n_eval)

        taus = []
        for idx_s in range(min(10, n_eval)):
            t_ab, _ = stats.kendalltau(np.abs(sv_list[0][idx_s]), np.abs(sv_list[1][idx_s]))
            taus.append(float(t_ab) if not np.isnan(t_ab) else 1.0)

        speed_rows.append({
            "method": f"{mname} Exact TreeSHAP",
            "n_eval_exact": n_eval,
            "batch_pred_ms": p_med,
            "batch_xai_ms": s_med,
            "batch_total_ms": tot_med,
            "norm_ms_per_1k": per_1k,
            "ms_per_cust_batch": per_1k / 1000.0,
            "single_p50_ms": float(np.percentile(single_times, 50)),
            "single_p95_ms": float(np.percentile(single_times, 95)),
            "kendall_tau_mean": float(np.mean(taus)),
        })

    lime_total_ms = float("nan")
    if HAS_LIME:
        bg_n = min(1500, len(X_tr_df))
        X_bg = X_tr_df.sample(n=bg_n, random_state=cfg.seed).values.astype(np.float64)
        expl = LimeTabularExplainer(
            training_data=X_bg,
            feature_names=list(X_tr_df.columns),
            class_names=["Retain", "Churn"],
            mode="classification",
            discretize_continuous=True,
            random_state=cfg.seed,
        )
        t0 = time.perf_counter()
        lime_vecs_r1 = []
        X_eval_np = X_eval.values.astype(np.float64)
        for i in range(n_eval):
            e1 = expl.explain_instance(
                X_eval_np[i],
                best_m.predict_proba,
                num_features=min(10, X_eval_np.shape[1]),
                num_samples=cfg.lime_num_samples,
            )
            if i < min(10, n_eval):
                v1 = np.zeros(X_eval_np.shape[1])
                for f_idx, w_val in e1.local_exp.get(1, []):
                    v1[f_idx] = w_val
                lime_vecs_r1.append(v1)
        lime_total_ms = (time.perf_counter() - t0) * 1000.0

        lime_taus = []
        expl2 = LimeTabularExplainer(
            training_data=X_bg,
            feature_names=list(X_tr_df.columns),
            class_names=["Retain", "Churn"],
            mode="classification",
            discretize_continuous=True,
            random_state=cfg.seed + 99,
        )
        for i in range(min(10, n_eval)):
            e2 = expl2.explain_instance(
                X_eval_np[i],
                best_m.predict_proba,
                num_features=min(10, X_eval_np.shape[1]),
                num_samples=cfg.lime_num_samples,
            )
            v2 = np.zeros(X_eval_np.shape[1])
            for f_idx, w_val in e2.local_exp.get(1, []):
                v2[f_idx] = w_val
            t_ab, _ = stats.kendalltau(np.abs(lime_vecs_r1[i]), np.abs(v2))
            lime_taus.append(float(t_ab) if not np.isnan(t_ab) else 0.0)

        speed_rows.append({
            "method": f"LIME Tabular (num_samples={cfg.lime_num_samples})",
            "n_eval_exact": n_eval,
            "batch_pred_ms": 0.0,
            "batch_xai_ms": lime_total_ms,
            "batch_total_ms": lime_total_ms,
            "norm_ms_per_1k": lime_total_ms * (1000.0 / n_eval),
            "ms_per_cust_batch": lime_total_ms / n_eval,
            "single_p50_ms": lime_total_ms / n_eval,
            "single_p95_ms": float("nan"),
            "kendall_tau_mean": float(np.mean(lime_taus)) if lime_taus else float("nan"),
        })

    for sr in speed_rows:
        sr["speedup_vs_lime"] = (
            float(lime_total_ms / max(sr["batch_total_ms"], 1e-6))
            if not np.isnan(lime_total_ms)
            else 1.0
        )

    n_glob = min(1500, len(X_te_df))
    sv_glob = exact_treeshap(best_gbdt_name, best_m, X_te_df.iloc[:n_glob])
    mean_abs = np.mean(np.abs(sv_glob), axis=0)
    top_idx = np.argsort(-mean_abs)[:10]
    global_top10 = [
        {"feature": str(X_te_df.columns[j]), "mean_abs_shap": float(mean_abs[j])} for j in top_idx
    ]

    p_sub, ep_sub, clv_sub = p_cal_te[:n_glob], ep_te[:n_glob], clv_te[:n_glob]
    pos_cand = np.where(ep_sub > 0)[0]
    neg_cand = np.where(ep_sub < 0)[0]
    tgt_i = int(pos_cand[np.argmin(np.abs(p_sub[pos_cand] - 0.45))]) if len(pos_cand) else int(np.argmax(ep_sub))
    skp_i = int(neg_cand[np.argmax(clv_sub[neg_cand])]) if len(neg_cand) else int(np.argmin(ep_sub))

    def pack_case(idx: int, label: str) -> Dict[str, Any]:
        sv_i = sv_glob[idx]
        ord_i = np.argsort(-np.abs(sv_i))[:6]
        return {
            "label": label,
            "p_cal": float(p_sub[idx]),
            "clv": float(clv_sub[idx]),
            "expected_profit": float(ep_sub[idx]),
            "top_drivers": [
                {"feature": str(X_te_df.columns[j]), "value": float(X_te_df.iloc[idx, j]), "shap": float(sv_i[j])}
                for j in ord_i
            ],
        }

    return {
        "best_gbdt": best_gbdt_name,
        "global_top10": global_top10,
        "local_cases": [pack_case(tgt_i, "TARGET (E[pi] > 0)"), pack_case(skp_i, "SKIP (E[pi] < 0)")],
        "speed_rows": speed_rows,
    }
