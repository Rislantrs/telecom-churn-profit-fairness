**Bahasa:** [English](./README.md) | Bahasa Indonesia

# Optimasi Keputusan Retensi Churn Telekomunikasi Berbasis Profit, Keadilan Kelompok, dan Nilai Shapley

Repositori resmi yang menyertai naskah *"Profit- and Fairness-Aware Retention Decision Optimization for Telecommunications Customer Churn"* (M Rislan Tristansyah, Ichwan Nul Ichsan — Program Studi Sistem Telekomunikasi, Universitas Pendidikan Indonesia).

## Ringkasan Arsitektur

Alur penelitian menghubungkan empat lapisan keputusan secara berurutan di dalam skema partisi 4-arah per lipatan (`48% Train-Fit`, `12% EarlyStop`, `20% CalibVal`, `20% Test`) pada validasi silang berstrata 5 lipatan (`seed=42`) sehingga seluruh statistik pra-pemrosesan, kalibrator, ambang keputusan, dan offset kelompok terisolasi dari himpunan uji:

1. **Lapisan 1 — Pemodelan Prediktif dan Kalibrasi Bersarang (`src/models.py`, `src/calibration.py`):** Mengevaluasi Logistic Regression, Random Forest, MLP (`max_iter=300`), LightGBM, XGBoost, dan CatBoost dengan pemilihan kalibrator *inner-OOF* 3 lipatan (Raw, Platt Scaling, Isotonic Regression, dan Beta Calibration) berdasarkan *Brier Score*.
2. **Lapisan 2 — Optimasi Keputusan Berbasis Laba (`src/profit.py`):** Menerapkan aturan target ekspektasi laba bersih individu (`E[pi_i] > 0`, Persamaan 3–5) beserta EMP Verbraken, dibandingkan dengan pembanding Treat-All, Naive `0,50`, F1-Optimal, Uniform Profit, Top-K Probabilitas, dan Top-K Ekspektasi Laba, serta dilengkapi uji stres misspesifikasi ekonomi (`gamma_aktual` dan `delta_aktual`) dan sensitivitas CLV/biaya kontak.
3. **Lapisan 3 — Audit dan Mitigasi Keadilan Kelompok (`src/fairness.py`):** Mengaudit *Demographic Parity Difference* (DPD), *Demographic Parity Ratio* (DPR), dan *Equalized Odds Difference* (EOD) pada dua atribut sensitif per dataset, membandingkan `GroupThr-DP` dan `GroupThr-EO` terhadap Fairlearn *Balanced Accuracy*, *ProfitScore ThresholdOptimizer*, dan *Cost-Weighted ExponentiatedGradient* dengan Bootstrap CI 95% OOF (1.000 resampel).
4. **Lapisan 4 — Exact TreeSHAP dan Audit Latensi (`src/explainability.py`):** Menghitung atribusi *Exact TreeSHAP* deterministik pada skala log-odds mentah (`tree_path_dependent`) serta mengukur langsung latensi *batch* multi-inti (`100` baris) dan kueri baris tunggal (`p50`/`p95`) terhadap LIME (`num_samples=1000`) tanpa ekstrapolasi.

## Dataset Acuan

Berkas CSV mentah tidak disertakan di repositori ini sesuai ketentuan lisensi penyedia data. Unduh ketiga dataset publik di bawah ini lalu letakkan berkas CSV (atau `.zip`) ke dalam folder `data/` sebelum menjalankan ulang eksperimen:

| Kohort Dataset | Baris | Fitur Dipakai | Laju Churn | Nama Berkas Target | Tautan Sumber Publik |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Iranian Telecom Churn | 3.150 | 13 (12 tanpa `Status`) | 15,71% | `Customer Churn.csv` | [UCI ML Repository (DOI: 10.24432/C5JW3Z)](https://doi.org/10.24432/C5JW3Z) |
| IBM Telco Expanded (Sintetis) | 7.043 | 38 | 26,54% | `telco.csv` | [Mendeley Data (edisi 50 kolom)](https://data.mendeley.com/datasets/phsxg9ssrf/1/files/0d1e29aa-e953-4342-a1ce-fbd540941762) |
| Cell2Cell Telecom | 51.047 | 58 | 28,82% | `cell2celltrain.csv` | [Kaggle Cell2Cell Dataset](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom) |

## Struktur Repositori

```text
telecom-churn-profit-fairness/
├── run_experiments.py                 # Skrip CLI utama untuk mereproduksi seluruh eksperimen
├── requirements.txt                   # Daftar dependensi pustaka Python
├── notebooks/
│   └── churn_retention_pipeline.ipynb # Notebook untuk eksekusi di Google Colab, Kaggle, atau lokal
├── src/
│   ├── config.py                      # Konfigurasi eksperimen, kontainer dataset, dan info lingkungan
│   ├── data_loader.py                 # Pembacaan dataset, pembersihan sentinel, dan penghapusan leakage
│   ├── preprocessing.py               # Imputasi, klip persentil, encoding, dan scaling khusus Train-Fit
│   ├── models.py                      # Pelatihan 6 model (LR, RF, MLP, LGBM, XGB, CatBoost)
│   ├── calibration.py                 # Kalibrasi Platt, Isotonic, Beta, Brier Score, dan ECE
│   ├── profit.py                      # Aturan Bayes-CLV, Verbraken EMP, dan pembanding kebijakan
│   ├── fairness.py                    # Metrik DPD/DPR/EOD, GroupThr, dan pembanding Fairlearn
│   ├── explainability.py              # Exact TreeSHAP dan uji kecepatan batch vs single-row vs LIME
│   ├── stats_eval.py                  # Bootstrap CI berpasangan dan uji-t terkoreksi Nadeau-Bengio
│   ├── pipeline.py                    # Orkestrator validasi silang 5-lipatan 4-lapisan per kohort
│   └── reporting.py                   # Ekspor tabel CSV, JSON lengkap, dan grafik misspesifikasi
└── results/                           # Keluaran eksperimen utama yang dirujuk pada Tabel 2-7 naskah
```

## Instalasi dan Reproduksi

```bash
pip install -r requirements.txt

# Verifikasi cepat 2 lipatan (sub-sampel Cell2Cell)
python run_experiments.py --data-dir ./data --smoke-test

# Reproduksi eksperimen penuh 5 lipatan
python run_experiments.py --data-dir ./data --output-dir results
```

Untuk eksekusi di Google Colab atau Kaggle, buka notebook [notebooks/churn_retention_pipeline.ipynb](./notebooks/churn_retention_pipeline.ipynb).

## Daftar Keluaran di `results/`

| Berkas | Keterangan dan Pemetaan ke Tabel Naskah |
| :--- | :--- |
| `environment.csv` | Versi Python, sistem operasi, CPU/GPU, dan pustaka eksekusi eksperimen |
| `dataset_summary.csv` | Ringkasan jumlah baris, fitur tersaring, laju *churn*, CLV median, dan atribut sensitif (Tabel 2) |
| `predictive_calibration_emp.csv` | ROC-AUC, PR-AUC, Brier Score, ECE, dan EMP Verbraken pada seluruh 6 model (Tabel 3) |
| `calibration_ablation.csv` | Ablasi strategi kalibrasi Lapisan 1 terhadap laba dan keadilan di seluruh model (Tabel 5A) |
| `decision_policies.csv` | Rerata laba, ROI, tingkat seleksi, dan F1 untuk 8 kebijakan keputusan (Tabel 4) |
| `significance_tests.csv` | Bootstrap CI 95% dan p-value uji-t terkoreksi Nadeau-Bengio 5 lipatan (Tabel 4) |
| `fairness_comparison.csv` | Perbandingan laba, DPD, DPR, TPR Gap, dan EOD lintas metode mitigasi keadilan (Tabel 6) |
| `fairness_bootstrap_ci.csv` | Interval kepercayaan Bootstrap OOF 95% untuk laba dan metrik keadilan (Tabel 6) |
| `sensitive_group_profiles.csv` | Profil ukuran sub-kelompok, laju *churn* dasar, dan CLV per atribut sensitif (Subbab 3.3) |
| `xai_latency_benchmark.csv` | Pengukuran waktu eksekusi *batch* (100 baris) dan kueri baris tunggal (`p50`/`p95`) vs LIME (Tabel 7) |
| `economic_misspecification.csv` | Kisi uji stres misspesifikasi parameter `gamma` dan `delta` (Tabel 5B, Gambar 3) |
| `clv_cost_sensitivity.csv` | Analisis sensitivitas pengali CLV (`0,5x–1,5x`) dan biaya kontak (`2–20`) (Tabel 5C) |
| `experiment_results.json` | Data JSON lengkap per lipatan, titik kurva Pareto, dan atribut pendorong TreeSHAP |
| `fig_misspecification.png` | Grafik batas kegagalan misspesifikasi ekonomi pada tiga kohort utama |

## Lisensi

Dirilis di bawah [Lisensi MIT](./LICENSE).
