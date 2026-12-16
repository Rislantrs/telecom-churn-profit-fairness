"""Four-layer 5-fold cross-validation experiment pipeline per dataset cohort."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .calibration import CalibratorWrapper, calc_predictive_metrics, compute_ece
from .config import MODEL_NAMES, DatasetBundle, ExperimentConfig
from .explainability import run_xai_benchmark
from .fairness import (
    ProfitGroupAdjuster,
    bootstrap_fairness_ci,
    fairness_metrics,
    run_cost_weighted_fairlearn,
    run_fairlearn_to,
)
from .models import train_model
from .preprocessing import LeakFreePreprocessor
from .profit import (
    eval_policy,
    expected_profit,
    realized_profit,
    topk_threshold_by_rate,
    tune_f1_threshold,
    tune_uniform_profit_threshold,
)
from .stats_eval import bootstrap_ci, nadeau_bengio_ttest


def run_cohort_experiment(bundle: DatasetBundle, cfg: ExperimentConfig) -> Dict[str, Any]:
    """Run leakage-isolated 4-way split evaluation across all four layers on one cohort."""
    print("=" * 72)
    print(f"Cohort: {bundle.name} ({len(bundle.y):,} rows, churn={bundle.y.mean() * 100:.2f}%)")
    print(f"  Sensitive attrs: primary={bundle.primary_sensitive}, secondary={bundle.secondary_sensitive}")

    y = bundle.y
    sens_p = bundle.sensitive_attrs[bundle.primary_sensitive]
    strat = pd.Series(y.astype(str)) + "__" + pd.Series(sens_p.astype(str))
    if strat.value_counts().min() < cfg.n_splits * 3:
        strat = pd.Series(y.astype(str))

    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)

    fold_pred_rows: List[Dict[str, Any]] = []
    fold_cal_ablation: List[Dict[str, Any]] = []
    fold_nested_pols: List[Dict[str, Any]] = []
    fold_best_gbdts: List[str] = []
    fold_ece_pairs: List[Tuple[float, float]] = []

    attr_results: Dict[str, Dict[str, Any]] = {
        ak: {
            "pareto_dp": {e: [] for e in cfg.fair_epsilons},
            "pareto_eo": {e: [] for e in cfg.fair_epsilons},
            "baselines": {},
            "oof_actions": {},
        }
        for ak in (bundle.primary_sensitive, bundle.secondary_sensitive)
    }

    oof_raw = np.zeros(len(y), dtype=np.float64)
    oof_cal = np.zeros(len(y), dtype=np.float64)
    oof_actions: Dict[str, np.ndarray] = {}
    xai_result: Optional[Dict[str, Any]] = None

    for fi, (dev_idx, te_idx) in enumerate(skf.split(bundle.X_raw, strat)):
        fseed = cfg.seed + fi * 100
        dev_s = (
            strat.iloc[dev_idx]
            if strat.iloc[dev_idx].value_counts().min() >= 4
            else pd.Series(y[dev_idx].astype(str))
        )
        tr_all_r, cal_r = next(
            StratifiedShuffleSplit(1, test_size=0.25, random_state=fseed).split(dev_idx, dev_s)
        )
        tr_all_idx, cal_idx = dev_idx[tr_all_r], dev_idx[cal_r]

        tr_s = (
            strat.iloc[tr_all_idx]
            if strat.iloc[tr_all_idx].value_counts().min() >= 4
            else pd.Series(y[tr_all_idx].astype(str))
        )
        tr_fit_r, es_r = next(
            StratifiedShuffleSplit(1, test_size=0.20, random_state=fseed + 1).split(tr_all_idx, tr_s)
        )
        tr_fit_idx, es_idx = tr_all_idx[tr_fit_r], tr_all_idx[es_r]

        # Fit preprocessing statistics strictly on Train-Fit (48% of cohort)
        prep = LeakFreePreprocessor().fit(bundle.X_raw.iloc[tr_fit_idx])
        X_tr_t, X_tr_s = prep.transform(bundle.X_raw.iloc[tr_fit_idx])
        X_es_t, _ = prep.transform(bundle.X_raw.iloc[es_idx])
        X_cal_t, X_cal_s = prep.transform(bundle.X_raw.iloc[cal_idx])
        X_te_t, X_te_s = prep.transform(bundle.X_raw.iloc[te_idx])

        y_tr, y_es, y_cal, y_te = y[tr_fit_idx], y[es_idx], y[cal_idx], y[te_idx]
        clv_cal, cinc_cal = bundle.clv[cal_idx], bundle.c_inc[cal_idx]
        clv_te, cinc_te = bundle.clv[te_idx], bundle.c_inc[te_idx]

        fold_models: Dict[str, Any] = {}
        fold_cals: Dict[str, CalibratorWrapper] = {}
        fold_pcal_oof: Dict[str, np.ndarray] = {}
        fold_pte: Dict[str, np.ndarray] = {}
        best_gbdt_brier, best_gbdt_name = float("inf"), "LightGBM"

        for mname in MODEL_NAMES:
            model, use_sc, tsec = train_model(mname, X_tr_t, X_tr_s, y_tr, X_es_t, y_es, cfg, fseed)
            Xc, Xt = (X_cal_s, X_te_s) if use_sc else (X_cal_t, X_te_t)
            rc = model.predict_proba(Xc)[:, 1]
            rt = model.predict_proba(Xt)[:, 1]

            # 3-fold inner OOF selection in CalibVal to prevent in-sample calibration bias
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=fseed + 7)
            best_cm, best_b, best_oof_c = "raw", float("inf"), np.clip(rc, 1e-6, 1 - 1e-6)

            for cm in ("raw", "platt", "isotonic", "beta"):
                oof_c = np.zeros(len(y_cal), dtype=np.float64)
                for itr, iva in inner_cv.split(rc, y_cal):
                    oof_c[iva] = CalibratorWrapper(cm).fit(rc[itr], y_cal[itr]).transform(rc[iva])
                b = float(brier_score_loss(y_cal, oof_c))
                if b < best_b:
                    best_b, best_cm, best_oof_c = b, cm, oof_c

                c_full = CalibratorWrapper(cm).fit(rc, y_cal)
                pt_v = c_full.transform(rt)
                ep_v = expected_profit(pt_v, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                pm_v = eval_policy(
                    y_te, (ep_v > 0.0).astype(np.int32), clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta
                )
                fm_v = fairness_metrics(y_te, (ep_v > 0.0).astype(np.int32), sens_p[te_idx])
                fold_cal_ablation.append({
                    "fold": fi,
                    "model": mname,
                    "cal_strategy": f"always_{cm}",
                    "brier": float(brier_score_loss(y_te, pt_v)),
                    "ece": compute_ece(y_te, pt_v),
                    "bayes_profit": pm_v["mean_profit"],
                    "dpd": fm_v["dpd"],
                    "eod": fm_v["eod"],
                })

            cal_obj = CalibratorWrapper(best_cm).fit(rc, y_cal)
            pt_cal = cal_obj.transform(rt)
            ep_nb = expected_profit(pt_cal, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
            pm_nb = eval_policy(
                y_te, (ep_nb > 0.0).astype(np.int32), clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta
            )
            fm_nb = fairness_metrics(y_te, (ep_nb > 0.0).astype(np.int32), sens_p[te_idx])
            fold_cal_ablation.append({
                "fold": fi,
                "model": mname,
                "cal_strategy": "nested_oof",
                "brier": float(brier_score_loss(y_te, pt_cal)),
                "ece": compute_ece(y_te, pt_cal),
                "bayes_profit": pm_nb["mean_profit"],
                "dpd": fm_nb["dpd"],
                "eod": fm_nb["eod"],
            })

            m_raw = calc_predictive_metrics(
                y_te, rt, clv_te, cinc_te, bundle.c_contact, cfg.delta, cfg.verbraken_beta_a, cfg.verbraken_beta_b
            )
            m_cal = calc_predictive_metrics(
                y_te, pt_cal, clv_te, cinc_te, bundle.c_contact, cfg.delta, cfg.verbraken_beta_a, cfg.verbraken_beta_b
            )
            fold_pred_rows.append(
                {"fold": fi, "model": mname, "best_cal": best_cm, "train_sec": tsec, "raw": m_raw, "cal": m_cal}
            )

            fold_models[mname] = model
            fold_cals[mname] = cal_obj
            fold_pcal_oof[mname] = best_oof_c
            fold_pte[mname] = pt_cal

            if mname in ("LightGBM", "XGBoost", "CatBoost") and best_b < best_gbdt_brier:
                best_gbdt_brier, best_gbdt_name = best_b, mname

        fold_best_gbdts.append(best_gbdt_name)
        rt_g = fold_models[best_gbdt_name].predict_proba(X_te_t)[:, 1]
        pc_g = fold_pcal_oof[best_gbdt_name]
        pt_g = fold_pte[best_gbdt_name]
        oof_raw[te_idx] = rt_g
        oof_cal[te_idx] = pt_g
        fold_ece_pairs.append((compute_ece(y_te, rt_g), compute_ece(y_te, pt_g)))

        ep_cal = expected_profit(pc_g, clv_cal, cinc_cal, bundle.c_contact, cfg.gamma, cfg.delta)
        ep_te_raw = expected_profit(rt_g, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
        ep_te = expected_profit(pt_g, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)

        t_f1 = tune_f1_threshold(y_cal, pc_g)
        t_unif = tune_uniform_profit_threshold(y_cal, pc_g, clv_cal, cinc_cal, bundle.c_contact, cfg.gamma, cfg.delta)
        bayes_rate_cal = float((ep_cal > 0.0).mean())
        unif_rate_cal = float((pc_g >= t_unif).mean())

        pols = {
            "Treat_All": np.ones(len(y_te), dtype=np.int32),
            "Naive_0.50": (rt_g >= 0.50).astype(np.int32),
            "F1_Optimal": (pt_g >= t_f1).astype(np.int32),
            "Uniform_Profit": (pt_g >= t_unif).astype(np.int32),
            "TopK_Prob": topk_threshold_by_rate(pt_g, bayes_rate_cal),
            "TopK_ExpProfit": topk_threshold_by_rate(ep_te, unif_rate_cal),
            "Bayes_CLV_Raw": (ep_te_raw > 0.0).astype(np.int32),
            "Bayes_CLV_Cal": (ep_te > 0.0).astype(np.int32),
        }
        for pname, act in pols.items():
            oof_actions.setdefault(pname, np.zeros(len(y), dtype=np.int32))[te_idx] = act
            pm = eval_policy(y_te, act, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
            fm = fairness_metrics(y_te, act, sens_p[te_idx])
            fold_nested_pols.append({"fold": fi, "model": best_gbdt_name, "policy": pname, **pm, **fm})

        for ak in (bundle.primary_sensitive, bundle.secondary_sensitive):
            s_arr = bundle.sensitive_attrs[ak]
            s_cal_a, s_te_a = s_arr[cal_idx], s_arr[te_idx]
            ar = attr_results[ak]

            for bname, b_act in [
                ("Unconstrained_Raw", pols["Bayes_CLV_Raw"]),
                ("Unconstrained_Cal", pols["Bayes_CLV_Cal"]),
            ]:
                pm = eval_policy(y_te, b_act, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                fm = fairness_metrics(y_te, b_act, s_te_a)
                ar["baselines"].setdefault(bname, []).append({**pm, **fm})
                ar["oof_actions"].setdefault(bname, np.zeros(len(y), dtype=np.int32))[te_idx] = b_act

            for eps in cfg.fair_epsilons:
                adj_dp = ProfitGroupAdjuster("dp", eps=eps).fit(ep_cal, s_cal_a)
                act_dp = adj_dp.predict(ep_te, s_te_a)
                pm_dp = eval_policy(y_te, act_dp, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                fm_dp = fairness_metrics(y_te, act_dp, s_te_a)
                ar["pareto_dp"][eps].append({**pm_dp, **fm_dp})
                if eps in (0.02, 0.05):
                    ar["oof_actions"].setdefault(f"GroupThr_DP_{eps:.2f}", np.zeros(len(y), dtype=np.int32))[
                        te_idx
                    ] = act_dp

                adj_eo = ProfitGroupAdjuster("eo", eps=eps).fit(ep_cal, s_cal_a, p_hat_val=pc_g)
                act_eo = adj_eo.predict(ep_te, s_te_a, p_hat=pt_g)
                pm_eo = eval_policy(y_te, act_eo, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                fm_eo = fairness_metrics(y_te, act_eo, s_te_a)
                ar["pareto_eo"][eps].append({**pm_eo, **fm_eo})
                if eps in (0.02, 0.05):
                    ar["oof_actions"].setdefault(f"GroupThr_EO_{eps:.2f}", np.zeros(len(y), dtype=np.int32))[
                        te_idx
                    ] = act_eo

            for cstr, bkey in [
                ("demographic_parity", "Fairlearn_BalAcc_DP"),
                ("equalized_odds", "Fairlearn_BalAcc_EO"),
            ]:
                fl_act = run_fairlearn_to(
                    fold_models[best_gbdt_name],
                    fold_cals[best_gbdt_name],
                    X_cal_t,
                    y_cal,
                    s_cal_a,
                    X_te_t,
                    s_te_a,
                    constraint=cstr,
                    seed=fseed,
                )
                if fl_act is not None:
                    pm = eval_policy(y_te, fl_act, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                    fm = fairness_metrics(y_te, fl_act, s_te_a)
                    ar["baselines"].setdefault(bkey, []).append({**pm, **fm})
                    ar["oof_actions"].setdefault(bkey, np.zeros(len(y), dtype=np.int32))[te_idx] = fl_act

            cw_dict = run_cost_weighted_fairlearn(
                ep_cal,
                ep_te,
                y_cal,
                clv_cal,
                cinc_cal,
                bundle.c_contact,
                s_cal_a,
                s_te_a,
                cfg.gamma,
                cfg.delta,
                seed=fseed,
            )
            for cw_name, cw_act in cw_dict.items():
                if cw_act is not None:
                    pm = eval_policy(y_te, cw_act, clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)
                    fm = fairness_metrics(y_te, cw_act, s_te_a)
                    ar["baselines"].setdefault(cw_name, []).append({**pm, **fm})
                    ar["oof_actions"].setdefault(cw_name, np.zeros(len(y), dtype=np.int32))[te_idx] = cw_act

        if fi == 0:
            gbdts = {k: fold_models[k] for k in ("LightGBM", "XGBoost", "CatBoost")}
            xai_result = run_xai_benchmark(
                gbdts, best_gbdt_name, X_tr_t, X_te_t, pt_g, ep_te, clv_te, cfg
            )

        p_naive = eval_policy(y_te, pols["Naive_0.50"], clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)["mean_profit"]
        p_unif = eval_policy(y_te, pols["Uniform_Profit"], clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)["mean_profit"]
        p_topk = eval_policy(y_te, pols["TopK_Prob"], clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)["mean_profit"]
        p_bayes = eval_policy(y_te, pols["Bayes_CLV_Cal"], clv_te, cinc_te, bundle.c_contact, cfg.gamma, cfg.delta)["mean_profit"]
        print(
            f"  Fold {fi + 1}/{cfg.n_splits} | GBDT={best_gbdt_name:8s} | "
            f"Naive={p_naive:6.2f}, Unif={p_unif:6.2f}, TopK_P={p_topk:6.2f}, Bayes={p_bayes:6.2f} {bundle.currency}"
        )

    df_np = pd.DataFrame(fold_nested_pols)
    best_mode = pd.Series(fold_best_gbdts).mode().iloc[0]
    prof_b = realized_profit(
        y, oof_actions["Bayes_CLV_Cal"], bundle.clv, bundle.c_inc, bundle.c_contact, cfg.gamma, cfg.delta
    )
    fb_vec = df_np[df_np["policy"] == "Bayes_CLV_Cal"]["mean_profit"].values

    significance = {}
    for comp in ("Naive_0.50", "F1_Optimal", "Uniform_Profit", "TopK_Prob", "TopK_ExpProfit", "Treat_All"):
        prof_c = realized_profit(
            y, oof_actions[comp], bundle.clv, bundle.c_inc, bundle.c_contact, cfg.gamma, cfg.delta
        )
        _, lo, hi = bootstrap_ci(prof_b - prof_c, n_boot=cfg.n_boot, seed=cfg.seed)
        fc_vec = df_np[df_np["policy"] == comp]["mean_profit"].values
        t_nb, p_nb = nadeau_bengio_ttest(fb_vec - fc_vec, test_frac=1.0 / cfg.n_splits)
        m_b = float(fb_vec.mean())
        m_c = float(fc_vec.mean())
        significance[f"Bayes_CLV_Cal_vs_{comp}"] = {
            "bayes_mean": m_b,
            "comp_mean": m_c,
            "gain": m_b - m_c,
            "rel_gain_pct": float((m_b - m_c) / max(abs(m_c), 1e-6) * 100.0),
            "ci95_low": lo,
            "ci95_high": hi,
            "nb_t": t_nb,
            "nb_p": p_nb,
        }

    # Economic misspecification stress grid: locked decisions evaluated under shifted true parameters
    ep_frozen = expected_profit(oof_cal, bundle.clv, bundle.c_inc, bundle.c_contact, cfg.gamma, cfg.delta)
    act_bayes_frozen = (ep_frozen > 0.0).astype(np.int32)
    misspec_rows = []
    for g_true in (0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        for d_true in (0.50, 0.75, 1.00):
            pb = float(realized_profit(y, act_bayes_frozen, bundle.clv, bundle.c_inc, bundle.c_contact, g_true, d_true).mean())
            pu = float(realized_profit(y, oof_actions["Uniform_Profit"], bundle.clv, bundle.c_inc, bundle.c_contact, g_true, d_true).mean())
            ptk = float(realized_profit(y, oof_actions["TopK_Prob"], bundle.clv, bundle.c_inc, bundle.c_contact, g_true, d_true).mean())
            pf1 = float(realized_profit(y, oof_actions["F1_Optimal"], bundle.clv, bundle.c_inc, bundle.c_contact, g_true, d_true).mean())
            pn = float(realized_profit(y, oof_actions["Naive_0.50"], bundle.clv, bundle.c_inc, bundle.c_contact, g_true, d_true).mean())
            misspec_rows.append({
                "gamma_true": g_true,
                "delta_true": d_true,
                "bayes_frozen_profit": pb,
                "uniform_frozen_profit": pu,
                "topk_prob_profit": ptk,
                "f1_frozen_profit": pf1,
                "naive_profit": pn,
                "bayes_minus_uniform": pb - pu,
                "bayes_minus_topk": pb - ptk,
            })

    clv_cost_sens = []
    for clv_mult in (0.5, 1.0, 1.5):
        for cc in (2.0, 5.0, 10.0, 20.0):
            clv_m = bundle.clv * clv_mult
            ep_m = expected_profit(oof_cal, clv_m, bundle.c_inc, cc, cfg.gamma, cfg.delta)
            pb = float(realized_profit(y, (ep_m > 0).astype(int), clv_m, bundle.c_inc, cc, cfg.gamma, cfg.delta).mean())
            best_pu = max(
                float(realized_profit(y, (oof_cal >= t).astype(int), clv_m, bundle.c_inc, cc, cfg.gamma, cfg.delta).mean())
                for t in np.linspace(0.05, 0.90, 35)
            )
            pn = float(realized_profit(y, (oof_raw >= 0.5).astype(int), clv_m, bundle.c_inc, cc, cfg.gamma, cfg.delta).mean())
            clv_cost_sens.append({
                "clv_mult": clv_mult,
                "c_contact": cc,
                "bayes_profit": pb,
                "uniform_oracle_profit": best_pu,
                "naive_profit": pn,
                "bayes_minus_uniform": pb - best_pu,
            })

    group_profiles, fairness_ci_rows = [], []
    for ak in (bundle.primary_sensitive, bundle.secondary_sensitive):
        s_arr = bundle.sensitive_attrs[ak]
        uncon_act = attr_results[ak]["oof_actions"]["Unconstrained_Cal"]
        for g in sorted(pd.unique(s_arr).tolist()):
            m = s_arr == g
            group_profiles.append({
                "attribute": ak,
                "group": g,
                "n": int(m.sum()),
                "share_pct": float(m.mean() * 100.0),
                "churn_rate_pct": float(y[m].mean() * 100.0),
                "median_clv": float(np.median(bundle.clv[m])),
                "mean_clv": float(np.mean(bundle.clv[m])),
                "unconstrained_sel_pct": float(uncon_act[m].mean() * 100.0),
            })
        for mname, o_act in attr_results[ak]["oof_actions"].items():
            ci_d = bootstrap_fairness_ci(
                y, o_act, s_arr, bundle.clv, bundle.c_inc, bundle.c_contact, cfg.gamma, cfg.delta,
                n_boot=cfg.n_boot, seed=cfg.seed,
            )
            fairness_ci_rows.append({
                "attribute": ak,
                "method": mname,
                "profit_mean": ci_d["profit"][0],
                "profit_lo": ci_d["profit"][1],
                "profit_hi": ci_d["profit"][2],
                "dpd": ci_d["dpd"][0],
                "dpd_lo": ci_d["dpd"][1],
                "dpd_hi": ci_d["dpd"][2],
                "dpr": ci_d["dpr"][0],
                "dpr_lo": ci_d["dpr"][1],
                "dpr_hi": ci_d["dpr"][2],
                "eod": ci_d["eod"][0],
                "eod_lo": ci_d["eod"][1],
                "eod_hi": ci_d["eod"][2],
            })

    pcurve = []
    for t in np.linspace(0.05, 0.90, 86):
        pm = eval_policy(y, (oof_cal >= t).astype(int), bundle.clv, bundle.c_inc, bundle.c_contact, cfg.gamma, cfg.delta)
        pcurve.append({"threshold": float(t), "mean_profit": pm["mean_profit"], "f1": pm["f1"]})

    def rel_bins(p_arr: np.ndarray) -> List[Dict[str, float]]:
        edges = np.linspace(0.0, 1.0, 11)
        out_b = []
        for i in range(10):
            m = (p_arr >= edges[i]) & (p_arr <= edges[i + 1] if i == 9 else p_arr < edges[i + 1])
            if m.sum() >= 5:
                out_b.append({"mean_pred": float(p_arr[m].mean()), "frac_pos": float(y[m].mean())})
        return out_b

    return {
        "meta": {
            "name": bundle.name,
            "short_name": bundle.short_name,
            "n_rows": len(y),
            "n_features": bundle.X_raw.shape[1],
            "churn_pct": round(float(y.mean() * 100.0), 2),
            "currency": bundle.currency,
            "median_clv": round(float(np.median(bundle.clv)), 2),
            "c_contact": bundle.c_contact,
            "primary_sensitive": bundle.primary_sensitive,
            "secondary_sensitive": bundle.secondary_sensitive,
        },
        "best_gbdt": best_mode,
        "fold_predictive": fold_pred_rows,
        "fold_cal_ablation": fold_cal_ablation,
        "fold_nested_policies": fold_nested_pols,
        "attr_results": {
            ak: {
                "pareto_dp": {str(e): v for e, v in av["pareto_dp"].items()},
                "pareto_eo": {str(e): v for e, v in av["pareto_eo"].items()},
                "baselines": av["baselines"],
            }
            for ak, av in attr_results.items()
        },
        "group_profiles": group_profiles,
        "fairness_ci_rows": fairness_ci_rows,
        "xai": xai_result,
        "significance": significance,
        "misspec_grid": misspec_rows,
        "clv_cost_sens": clv_cost_sens,
        "profit_curve": pcurve,
        "bayes_mean_profit": float(fb_vec.mean()),
        "calib_bins": {
            "raw": rel_bins(oof_raw),
            "cal": rel_bins(oof_cal),
            "raw_ece": float(np.mean([x[0] for x in fold_ece_pairs])),
            "cal_ece": float(np.mean([x[1] for x in fold_ece_pairs])),
        },
    }
