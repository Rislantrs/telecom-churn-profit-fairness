**Language:** English | [Bahasa Indonesia](./README_ID.md)

# Profit- and Fairness-Aware Retention Decision Optimization for Telecommunications Customer Churn

Official research repository accompanying the manuscript *"Profit- and Fairness-Aware Retention Decision Optimization for Telecommunications Customer Churn"* (M Rislan Tristansyah, Ichwan Nul Ichsan — Telecommunication Systems Study Program, Universitas Pendidikan Indonesia).

## Architecture Overview

The pipeline connects four sequential decision layers under a strict 4-way split per fold (`48% Train-Fit`, `12% EarlyStop`, `20% CalibVal`, `20% Test`) across 5-fold stratified cross-validation (`seed=42`) so all preprocessing statistics, calibrators, thresholds, and group offsets remain isolated from held-out test folds:

1. **Layer 1 — Predictive Modeling & Nested Probability Calibration (`src/models.py`, `src/calibration.py`):** Evaluates Logistic Regression, Random Forest, MLP (`max_iter=300`), LightGBM, XGBoost, and CatBoost using 3-fold inner out-of-fold (OOF) Brier Score selection across Raw, Platt Scaling, Isotonic Regression, and Beta Calibration.
2. **Layer 2 — Profit-Driven Decision Optimization (`src/profit.py`):** Applies individual expected-profit targeting (`E[pi_i] > 0`, Eqs. 3–5) with Verbraken EMP evaluation, benchmarked against Treat-All, Naive `0.50`, F1-Optimal, Uniform Profit, Top-K Probability, and Top-K Expected Profit baselines, alongside economic misspecification stress testing (`gamma_actual` and `delta_actual`) and CLV/cost sensitivity checks.
3. **Layer 3 — Group Fairness Auditing & Mitigation (`src/fairness.py`):** Audits Demographic Parity Difference (DPD), Demographic Parity Ratio (DPR), and Equalized Odds Difference (EOD) across two sensitive attributes per dataset, evaluating `GroupThr-DP` and `GroupThr-EO` against Fairlearn balanced-accuracy `ThresholdOptimizer`, ProfitScore `ThresholdOptimizer`, and cost-weighted `ExponentiatedGradient` with 1,000-resample paired OOF bootstrap 95% confidence intervals.
4. **Layer 4 — Exact TreeSHAP & Runtime Benchmarking (`src/explainability.py`):** Computes deterministic raw log-odds `tree_path_dependent` TreeSHAP attributions and directly benchmarks multi-core batch throughput (`100` rows) and single-row CRM query latency (`p50`/`p95`) against LIME (`num_samples=1000`) without extrapolation.

## Benchmark Datasets

Due to licensing and redistribution terms, raw CSV files are not stored in this repository. Download the datasets from their public sources and place the CSV (or `.zip`) files inside a `data/` directory before re-running experiments:

| Cohort | Rows | Retained Features | Churn Rate | Target File | Public Source |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Iranian Telecom Churn | 3,150 | 13 (12 without `Status`) | 15.71% | `Customer Churn.csv` | [UCI ML Repository (DOI: 10.24432/C5JW3Z)](https://doi.org/10.24432/C5JW3Z) |
| IBM Telco Expanded (Synthetic) | 7,043 | 38 | 26.54% | `telco.csv` | [Mendeley Data (50-col edition)](https://data.mendeley.com/datasets/phsxg9ssrf/1/files/0d1e29aa-e953-4342-a1ce-fbd540941762) |
| Cell2Cell Telecom | 51,047 | 58 | 28.82% | `cell2celltrain.csv` | [Kaggle Cell2Cell Dataset](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom) |

## Repository Structure

```text
telecom-churn-profit-fairness/
├── run_experiments.py                 # Main CLI runner reproducing all experiments
├── requirements.txt                   # Python package requirements
├── notebooks/
│   └── churn_retention_pipeline.ipynb # Interactive notebook for Colab, Kaggle, or local execution
├── src/
│   ├── config.py                      # ExperimentConfig, DatasetBundle, and environment metadata
│   ├── data_loader.py                 # Cohort ingestion, sentinel cleaning, and leakage removal
│   ├── preprocessing.py               # Train-Fit-isolated imputation, clipping, encoding, and scaling
│   ├── models.py                      # Classifier training routines (LR, RF, MLP, LGBM, XGB, CatBoost)
│   ├── calibration.py                 # Platt, Isotonic, Beta calibration, Brier Score, and ECE
│   ├── profit.py                      # Bayes-CLV policy, Verbraken EMP, and baseline thresholds
│   ├── fairness.py                    # DPD/DPR/EOD metrics, GroupThr, and Fairlearn baselines
│   ├── explainability.py              # Exact TreeSHAP attributions and batch/single-row latency benchmark
│   ├── stats_eval.py                  # Paired OOF bootstrap CIs and 5-fold Nadeau-Bengio t-test
│   ├── pipeline.py                    # Four-layer 5-fold CV orchestrator per cohort
│   └── reporting.py                   # CSV, JSON, and misspecification plot exporters
└── results/                           # Pre-computed outputs matching Tables 2-7 in the manuscript
```

## Installation and Reproduction

```bash
pip install -r requirements.txt

# Quick 2-fold smoke verification (subsampled Cell2Cell)
python run_experiments.py --data-dir ./data --smoke-test

# Full 5-fold experimental suite
python run_experiments.py --data-dir ./data --output-dir results
```

For Google Colab or Kaggle execution, open [notebooks/churn_retention_pipeline.ipynb](./notebooks/churn_retention_pipeline.ipynb).

## Output Artifacts in `results/`

| File | Description & Manuscript Mapping |
| :--- | :--- |
| `environment.csv` | Python, OS, CPU/GPU, and library versions (`scikit-learn 1.6.1`, `LightGBM 4.6.0`, `XGBoost 3.4.1`, `CatBoost 1.2.10`, `Fairlearn 0.15.0`, `SHAP 0.54.1`) |
| `dataset_summary.csv` | Cohort dimensions, churn prevalence, median CLV, and sensitive attributes (Table 2) |
| `predictive_calibration_emp.csv` | 5-fold ROC-AUC, PR-AUC, Brier Score, ECE, and Verbraken EMP across all 6 models (Table 3) |
| `calibration_ablation.csv` | Layer 1 ablation across all calibration strategies and models (Table 5A) |
| `decision_policies.csv` | Held-out profit, ROI, targeting rate, and F1 across all 8 policies (Table 4) |
| `significance_tests.csv` | 1,000-resample Bootstrap CIs and 5-fold Nadeau-Bengio corrected t-test p-values (Table 4) |
| `fairness_comparison.csv` | DPD, DPR, TPR Gap, EOD, and mean profit comparison (Table 6) |
| `fairness_bootstrap_ci.csv` | 95% OOF Bootstrap confidence intervals for profit and fairness metrics (Table 6) |
| `sensitive_group_profiles.csv` | Subgroup sample counts, base churn rates, and median/mean CLV (Section 3.3) |
| `xai_latency_benchmark.csv` | Exact batch (`100` rows) and single-row (`p50`/`p95`) latency vs LIME (Table 7) |
| `economic_misspecification.csv` | Economic stress grid varying actual `gamma` and `delta` under frozen `0.30/1.00` rules (Table 5B, Figure 3) |
| `clv_cost_sensitivity.csv` | Sensitivity grid across CLV multipliers (`0.5x–1.5x`) and contact costs (`2–20`) (Table 5C) |
| `experiment_results.json` | Complete serialized fold metrics, Pareto points, and global/local TreeSHAP drivers |
| `fig_misspecification.png` | Economic misspecification failure-boundary curves for all primary cohorts |

## License

Released under the [MIT License](./LICENSE).
