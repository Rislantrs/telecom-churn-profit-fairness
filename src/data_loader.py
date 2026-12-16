"""Dataset discovery, ingestion, and schema sanitization (Section 2.2)."""

from __future__ import annotations

import os
import zipfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .config import DatasetBundle, ExperimentConfig


def find_data_source(
    target_csv_names: List[str], data_dir: Optional[str] = None
) -> Tuple[str, Optional[str]]:
    """Locate target CSV files directly or inside archives under data_dir or standard paths."""
    search_roots = []
    if data_dir:
        search_roots.append(data_dir)
    search_roots.extend([
        os.path.join(os.getcwd(), "data"),
        os.getcwd(),
        "/content/drive/MyDrive",
        "/content",
        "/kaggle/input",
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ])

    targets_lower = {name.lower() for name in target_csv_names}
    visited = set()

    for root in search_roots:
        if not root or not os.path.exists(root):
            continue
        norm_root = os.path.abspath(root)
        if norm_root in visited:
            continue
        visited.add(norm_root)

        for dirpath, _, filenames in os.walk(norm_root):
            for fname in filenames:
                low = fname.lower()
                full_path = os.path.join(dirpath, fname)
                if low in targets_lower:
                    return full_path, None
                if low.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(full_path, "r") as zf:
                            for member in zf.namelist():
                                if os.path.basename(member).lower() in targets_lower:
                                    return full_path, member
                    except Exception:
                        pass

    raise FileNotFoundError(
        f"Dataset file not found: {target_csv_names}. Place raw CSV or ZIP files inside ./data/ or pass --data-dir."
    )


def read_csv_flexible(path: str, zip_member: Optional[str] = None, **kwargs) -> pd.DataFrame:
    if zip_member is None:
        return pd.read_csv(path, **kwargs)
    with zipfile.ZipFile(path, "r") as zf:
        with zf.open(zip_member) as handle:
            return pd.read_csv(handle, **kwargs)


def load_iranian_churn(
    cfg: ExperimentConfig, drop_status: bool = False, data_dir: Optional[str] = None
) -> DatasetBundle:
    """Cohort 1A/1B: UCI Iranian Telecom Churn (3,150 rows; optional Status proxy ablation)."""
    path, member = find_data_source(["Customer Churn.csv"], data_dir=data_dir)
    df = read_csv_flexible(path, member, encoding="utf-8-sig")
    df.columns = [" ".join(c.strip().split()) for c in df.columns]

    y = df["Churn"].astype(np.int32).values
    cv_raw = pd.to_numeric(df["Customer Value"], errors="coerce").fillna(0.0).values.astype(np.float64)
    clv = np.clip(cv_raw, 50.0, None)
    c_inc = np.clip(0.08 * clv, 10.0, None)
    c_contact = 10.0

    age_grp = df["Age Group"].astype(int).values
    age_tier = np.where(age_grp <= 2, "Young_LE25", np.where(age_grp == 3, "Adult_30", "Older_GE45"))
    tariff = np.where(df["Tariff Plan"].astype(int).values == 1, "PayAsYouGo", "Contractual")

    drop_cols = ["Churn", "Age", "Customer Value"]
    if drop_status:
        drop_cols.append("Status")
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    X.columns = [c.replace(" ", "_") for c in X.columns]
    X["Avg_Sec_Per_Call"] = (X["Seconds_of_Use"] / (X["Frequency_of_use"] + 1.0)).astype(np.float32)
    X["Failure_Rate"] = (X["Call_Failure"] / (X["Frequency_of_use"] + 1.0)).astype(np.float32)

    return DatasetBundle(
        name="Iranian Telecom (No Status)" if drop_status else "Iranian Telecom Churn",
        short_name="Iranian_NoStatus" if drop_status else "Iranian_Churn",
        X_raw=X,
        y=y,
        clv=clv,
        c_inc=c_inc,
        c_contact=c_contact,
        currency="Unit",
        sensitive_attrs={"AgeTier": age_tier, "TariffPlan": tariff},
        primary_sensitive="AgeTier",
        secondary_sensitive="TariffPlan",
        dropped_columns=drop_cols,
        notes="Status proxy ablation cohort." if drop_status else "Explicit Customer Value separated for Layer 2.",
    )


def load_ibm_telco(cfg: ExperimentConfig, data_dir: Optional[str] = None) -> DatasetBundle:
    """Cohort 2: IBM Telco Customer Churn Expanded (7,043 rows, 38 retained features)."""
    path, member = find_data_source(["telco.csv"], data_dir=data_dir)
    df = read_csv_flexible(path, member, encoding="utf-8-sig")
    y = (df["Churn Label"].astype(str).str.strip().str.lower() == "yes").astype(np.int32).values

    cltv_raw = pd.to_numeric(df["CLTV"], errors="coerce").fillna(df["CLTV"].median()).values.astype(np.float64)
    monthly = pd.to_numeric(df["Monthly Charge"], errors="coerce").fillna(df["Monthly Charge"].median()).values.astype(np.float64)
    clv = np.clip(0.25 * cltv_raw, 50.0, None)
    c_inc = np.clip(1.0 * monthly, 5.0, None)
    c_contact = 10.0

    sensitive_attrs = {
        "SeniorCitizen": np.where(df["Senior Citizen"].astype(str).str.strip() == "Yes", "Senior", "Non-Senior"),
        "Gender": df["Gender"].astype(str).str.strip().values,
    }

    # Drop ID/location metadata, CLTV, and 5 post-churn/target-leakage attributes (Section 2.2)
    drop_cols = [
        "Customer ID", "Country", "State", "Quarter", "City", "Zip Code",
        "Customer Status", "Churn Label", "Churn Category", "Churn Reason",
        "Churn Score", "Satisfaction Score", "CLTV",
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    if "Offer" in X.columns:
        X["Offer"] = X["Offer"].fillna("No_Offer").astype(str)
    if "Internet Type" in X.columns:
        X["Internet Type"] = X["Internet Type"].fillna("No_Internet").astype(str)

    tenure = pd.to_numeric(X["Tenure in Months"], errors="coerce").fillna(1.0).clip(lower=1.0)
    tot_rev = pd.to_numeric(X["Total Revenue"], errors="coerce").fillna(0.0)
    X["Avg_Revenue_Per_Month"] = (tot_rev / tenure).astype(np.float32)

    return DatasetBundle(
        name="IBM Telco Expanded",
        short_name="IBM_Telco",
        X_raw=X,
        y=y,
        clv=clv,
        c_inc=c_inc,
        c_contact=c_contact,
        currency="USD",
        sensitive_attrs=sensitive_attrs,
        primary_sensitive="SeniorCitizen",
        secondary_sensitive="Gender",
        dropped_columns=drop_cols,
        notes="Synthetic benchmark with post-churn leakage and CLTV columns removed.",
    )


def load_cell2cell(cfg: ExperimentConfig, data_dir: Optional[str] = None) -> DatasetBundle:
    """Cohort 3: Cell2Cell Telecom Churn (51,047 rows, sentinel cleaning applied)."""
    path, member = find_data_source(["cell2celltrain.csv"], data_dir=data_dir)
    df = read_csv_flexible(path, member, encoding="utf-8-sig", na_values=["NA", "na", "NaN", ""])
    if cfg.cell2cell_max_rows is not None and len(df) > cfg.cell2cell_max_rows:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=cfg.cell2cell_max_rows, random_state=cfg.seed)
        idx, _ = next(sss.split(df, df["Churn"].astype(str)))
        df = df.iloc[idx].reset_index(drop=True)

    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(np.int32).values
    rev_raw = pd.to_numeric(df["MonthlyRevenue"], errors="coerce")
    rev_clean = rev_raw.fillna(float(rev_raw.median())).clip(lower=0.0).values.astype(np.float64)
    rev_clv = np.clip(rev_clean, 0.0, float(np.percentile(rev_clean, 99.5)))
    clv = 12.0 * rev_clv
    c_inc = np.clip(1.0 * rev_clv, 5.0, None)
    c_contact = 10.0

    prizm = df["PrizmCode"].fillna("Other").astype(str).str.strip().values
    cred_num = df["CreditRating"].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(4).values
    cred_tier = np.where(cred_num <= 2, "High_Credit", np.where(cred_num <= 4, "Mid_Credit", "Low_Credit"))

    drop_cols = ["CustomerID", "Churn"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    # Convert domain sentinel codes to NaN prior to Train-Fit imputation
    if "CurrentEquipmentDays" in X.columns:
        ced = pd.to_numeric(X["CurrentEquipmentDays"], errors="coerce")
        X["CurrentEquipmentDays"] = ced.mask(ced < 0, np.nan)
    if "MonthlyRevenue" in X.columns:
        X["MonthlyRevenue"] = pd.to_numeric(X["MonthlyRevenue"], errors="coerce").clip(lower=0.0)
    if "TotalRecurringCharge" in X.columns:
        X["TotalRecurringCharge"] = pd.to_numeric(X["TotalRecurringCharge"], errors="coerce").clip(lower=0.0)
    for age_col in ("AgeHH1", "AgeHH2"):
        if age_col in X.columns:
            vals = pd.to_numeric(X[age_col], errors="coerce")
            X[age_col] = vals.mask(vals <= 0, np.nan)
    if "HandsetPrice" in X.columns:
        X["HandsetPrice"] = pd.to_numeric(X["HandsetPrice"].replace("Unknown", np.nan), errors="coerce")
    if "IncomeGroup" in X.columns:
        ig = pd.to_numeric(X["IncomeGroup"], errors="coerce")
        X["IncomeGroup"] = ig.mask(ig <= 0, np.nan)
    if "CreditRating" in X.columns:
        X["CreditRating"] = X["CreditRating"].astype(str).str.extract(r"(\d+)")[0].astype(np.float32)
    if "ServiceArea" in X.columns:
        X["ServiceArea_Metro"] = X["ServiceArea"].fillna("UNK").astype(str).str[:3]
        X = X.drop(columns=["ServiceArea"])

    X["Overage_Ratio"] = (
        pd.to_numeric(X["OverageMinutes"], errors="coerce").fillna(0.0)
        / (pd.to_numeric(X["MonthlyMinutes"], errors="coerce").fillna(0.0) + 1.0)
    ).astype(np.float32)
    X["Dropped_Rate"] = (
        pd.to_numeric(X["DroppedBlockedCalls"], errors="coerce").fillna(0.0)
        / (
            pd.to_numeric(X["OutboundCalls"], errors="coerce").fillna(0.0)
            + pd.to_numeric(X["ReceivedCalls"], errors="coerce").fillna(0.0)
            + 1.0
        )
    ).astype(np.float32)

    return DatasetBundle(
        name="Cell2Cell Telecom",
        short_name="Cell2Cell",
        X_raw=X,
        y=y,
        clv=clv,
        c_inc=c_inc,
        c_contact=c_contact,
        currency="USD",
        sensitive_attrs={"PrizmCode": prizm, "CreditTier": cred_tier},
        primary_sensitive="PrizmCode",
        secondary_sensitive="CreditTier",
        dropped_columns=drop_cols + ["ServiceArea"],
        notes="Wireless carrier CDR, device, and billing benchmark.",
    )
