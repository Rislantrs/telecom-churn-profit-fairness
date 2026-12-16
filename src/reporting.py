"""CSV, JSON, and figure export routines for all experimental tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import MODEL_NAMES


def export_outputs(all_res: Dict[str, Any], env_info: Dict[str, Any], out_dir: Path) -> None:
    """Serialize experimental summaries to CSV tables, JSON, and PNG plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#444444"})

    pd.DataFrame([env_info]).to_csv(out_dir / "environment.csv", index=False)

    t1, t2, t2_ab, t3, t4, t4_ci, t4_gp, t5, t6_ms, t7_clv = [], [], [], [], [], [], [], [], [], []

    for dkey, res in all_res.items():
        t1.append(res["meta"])

        dfp = pd.DataFrame(res["fold_predictive"])
        for mname in MODEL_NAMES:
            sub = dfp[dfp["model"] == mname]
            mode_c = sub["best_cal"].mode().iloc[0]
            r_df = pd.DataFrame(sub["raw"].tolist())
            c_df = pd.DataFrame(sub["cal"].tolist())
            t2.append({
                "Dataset": dkey,
                "Model": mname,
                "Best_Cal_Mode": mode_c,
                "ROC_AUC": f"{c_df['roc_auc'].mean():.4f} ± {c_df['roc_auc'].std():.4f}",
                "PR_AUC": f"{c_df['pr_auc'].mean():.4f} ± {c_df['pr_auc'].std():.4f}",
                "Brier_Raw": round(float(r_df["brier"].mean()), 4),
                "Brier_Cal": round(float(c_df["brier"].mean()), 4),
                "ECE_Raw": round(float(r_df["ece"].mean()), 4),
                "ECE_Cal": round(float(c_df["ece"].mean()), 4),
                "EMP_Verbraken": f"{c_df['emp'].mean():.2f} ± {c_df['emp'].std():.2f}",
                "Train_Sec": round(float(sub["train_sec"].mean()), 2),
            })

        dfa = pd.DataFrame(res["fold_cal_ablation"])
        for mname in MODEL_NAMES:
            for cs in ("always_raw", "always_platt", "always_isotonic", "always_beta", "nested_oof"):
                sub = dfa[(dfa["model"] == mname) & (dfa["cal_strategy"] == cs)]
                t2_ab.append({
                    "Dataset": dkey,
                    "Model": mname,
                    "Cal_Strategy": cs,
                    "Brier_Mean": round(float(sub["brier"].mean()), 4),
                    "ECE_Mean": round(float(sub["ece"].mean()), 4),
                    "Bayes_Profit": round(float(sub["bayes_profit"].mean()), 3),
                    "DPD": round(float(sub["dpd"].mean()), 4),
                    "EOD": round(float(sub["eod"].mean()), 4),
                })

        df_np = pd.DataFrame(res["fold_nested_policies"])
        for pname in (
            "Treat_All",
            "Naive_0.50",
            "F1_Optimal",
            "Uniform_Profit",
            "TopK_Prob",
            "TopK_ExpProfit",
            "Bayes_CLV_Raw",
            "Bayes_CLV_Cal",
        ):
            sub = df_np[df_np["policy"] == pname]
            t3.append({
                "Dataset": dkey,
                "Best_GBDT": res["best_gbdt"],
                "Policy": pname,
                "Profit_Mean": round(float(sub["mean_profit"].mean()), 3),
                "Profit_Std": round(float(sub["mean_profit"].std()), 3),
                "ROI_Pct": round(float(sub["roi_pct"].mean()), 1),
                "Sel_Rate_Pct": round(float(sub["sel_rate"].mean() * 100.0), 1),
                "F1": round(float(sub["f1"].mean()), 4),
                "DPD": round(float(sub["dpd"].mean()), 4),
                "EOD": round(float(sub["eod"].mean()), 4),
            })

        for ak, ar in res["attr_results"].items():
            for bname, rows in ar["baselines"].items():
                if not rows:
                    continue
                db = pd.DataFrame(rows)
                t4.append({
                    "Dataset": dkey,
                    "Sensitive_Attr": ak,
                    "Method": bname,
                    "Profit_Mean": round(float(db["mean_profit"].mean()), 3),
                    "Profit_Std": round(float(db["mean_profit"].std()), 3),
                    "DPD": round(float(db["dpd"].mean()), 4),
                    "DPR": round(float(db["dpr"].mean()), 4),
                    "TPR_Gap": round(float(db["tpr_gap"].mean()), 4),
                    "EOD": round(float(db["eod"].mean()), 4),
                    "Sel_Rate_Pct": round(float(db["sel_rate"].mean() * 100.0), 1),
                })
            for mode_lbl, pdict in [("GroupThr_DP", ar["pareto_dp"]), ("GroupThr_EO", ar["pareto_eo"])]:
                for eps_str, rows in pdict.items():
                    if float(eps_str) in (0.02, 0.05, 0.10):
                        dp = pd.DataFrame(rows)
                        t4.append({
                            "Dataset": dkey,
                            "Sensitive_Attr": ak,
                            "Method": f"{mode_lbl}_eps={eps_str}",
                            "Profit_Mean": round(float(dp["mean_profit"].mean()), 3),
                            "Profit_Std": round(float(dp["mean_profit"].std()), 3),
                            "DPD": round(float(dp["dpd"].mean()), 4),
                            "DPR": round(float(dp["dpr"].mean()), 4),
                            "TPR_Gap": round(float(dp["tpr_gap"].mean()), 4),
                            "EOD": round(float(dp["eod"].mean()), 4),
                            "Sel_Rate_Pct": round(float(dp["sel_rate"].mean() * 100.0), 1),
                        })

        for r in res["fairness_ci_rows"]:
            t4_ci.append({"Dataset": dkey, **r})
        for r in res["group_profiles"]:
            t4_gp.append({"Dataset": dkey, **r})
        for sr in res["xai"]["speed_rows"]:
            t5.append({"Dataset": dkey, **sr})
        for r in res["misspec_grid"]:
            t6_ms.append({"Dataset": dkey, **r})
        for r in res["clv_cost_sens"]:
            t7_clv.append({"Dataset": dkey, **r})

    pd.DataFrame(t1).to_csv(out_dir / "dataset_summary.csv", index=False)
    pd.DataFrame(t2).to_csv(out_dir / "predictive_calibration_emp.csv", index=False)
    pd.DataFrame(t2_ab).to_csv(out_dir / "calibration_ablation.csv", index=False)
    pd.DataFrame(t3).to_csv(out_dir / "decision_policies.csv", index=False)
    pd.DataFrame(t4).to_csv(out_dir / "fairness_comparison.csv", index=False)
    pd.DataFrame(t4_ci).to_csv(out_dir / "fairness_bootstrap_ci.csv", index=False)
    pd.DataFrame(t4_gp).to_csv(out_dir / "sensitive_group_profiles.csv", index=False)
    pd.DataFrame(t5).to_csv(out_dir / "xai_latency_benchmark.csv", index=False)
    pd.DataFrame(t6_ms).to_csv(out_dir / "economic_misspecification.csv", index=False)
    pd.DataFrame(t7_clv).to_csv(out_dir / "clv_cost_sensitivity.csv", index=False)

    sig_rows = [
        {"Dataset": dk, "Comparison": comp_name, **sv}
        for dk, res in all_res.items()
        for comp_name, sv in res["significance"].items()
    ]
    pd.DataFrame(sig_rows).to_csv(out_dir / "significance_tests.csv", index=False)

    with open(out_dir / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, default=str)

    plot_keys = [k for k in ("Iranian_Churn", "IBM_Telco", "Cell2Cell") if k in all_res]
    if plot_keys:
        fig, axes = plt.subplots(1, len(plot_keys), figsize=(4.8 * len(plot_keys), 4.0), dpi=300)
        if len(plot_keys) == 1:
            axes = [axes]
        for i, dk in enumerate(plot_keys):
            ax = axes[i]
            ms = pd.DataFrame(all_res[dk]["misspec_grid"])
            m_d1 = ms[ms["delta_true"] == 1.0]
            ax.plot(m_d1["gamma_true"], m_d1["bayes_frozen_profit"], "o-", lw=2, color="#1565C0", label="Bayes-CLV (gamma=0.30)")
            ax.plot(m_d1["gamma_true"], m_d1["uniform_frozen_profit"], "s--", lw=1.6, color="#E65100", label="Uniform Profit")
            ax.plot(m_d1["gamma_true"], m_d1["topk_prob_profit"], "^:", lw=1.6, color="#2E7D32", label="Top-K Prob")
            ax.plot(m_d1["gamma_true"], m_d1["naive_profit"], "d:", lw=1.3, color="#616161", label="Naive 0.50")
            ax.axvline(0.30, ls=":", color="gray", lw=0.9)
            ax.set_title(all_res[dk]["meta"]["name"], fontweight="bold")
            ax.set_xlabel("Actual Acceptance Rate (gamma)")
            ax.set_ylabel(f"Mean Profit ({all_res[dk]['meta']['currency']})")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        plt.tight_layout()
        fig.savefig(out_dir / "fig_misspecification.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"[SAVED] Outputs written to: {out_dir}")
