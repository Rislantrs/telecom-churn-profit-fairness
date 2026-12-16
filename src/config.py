"""Experiment configuration and environment metadata collection."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import catboost
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    import fairlearn

    HAS_FAIRLEARN = True
except Exception:
    HAS_FAIRLEARN = False

try:
    import lime

    HAS_LIME = True
except Exception:
    HAS_LIME = False

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


MODEL_NAMES: Tuple[str, ...] = (
    "LogisticRegression",
    "RandomForest",
    "MLP",
    "LightGBM",
    "XGBoost",
    "CatBoost",
)


@dataclass
class ExperimentConfig:
    """Hyperparameters and protocol settings matching Section 2 of the manuscript."""

    seed: int = 42
    n_splits: int = 5
    smoke_test: bool = False
    cell2cell_max_rows: Optional[int] = None

    # Baseline retention economics (Section 2.3, Eqs. 3-5)
    gamma: float = 0.30
    delta: float = 1.00
    verbraken_beta_a: float = 6.0
    verbraken_beta_b: float = 14.0

    # Fairness disparity tolerance grid for Pareto sweep (Section 2.4)
    fair_epsilons: Tuple[float, ...] = (0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 1.00)

    # Layer 4 XAI latency evaluation on identical held-out rows (Section 2.5)
    xai_eval_n: int = 100
    xai_batch_repeats: int = 3
    xai_single_n: int = 100
    lime_num_samples: int = 1000
    shap_stability_repeats: int = 3

    n_boot: int = 1000
    output_dir: str = "results"

    def apply_smoke_test(self) -> None:
        """Reduce folds and sample counts for fast end-to-end verification."""
        self.smoke_test = True
        self.n_splits = 2
        self.cell2cell_max_rows = 3_000
        self.xai_eval_n = 25
        self.xai_batch_repeats = 2
        self.xai_single_n = 25
        self.lime_num_samples = 300
        self.n_boot = 250


@dataclass
class DatasetBundle:
    """Container for sanitized features, labels, economic terms, and sensitive groups."""

    name: str
    short_name: str
    X_raw: pd.DataFrame
    y: np.ndarray
    clv: np.ndarray
    c_inc: np.ndarray
    c_contact: float
    currency: str
    sensitive_attrs: Dict[str, np.ndarray]
    primary_sensitive: str
    secondary_sensitive: str
    dropped_columns: List[str]
    notes: str


def collect_environment_info() -> Dict[str, Any]:
    """Capture runtime software versions and hardware specifications."""
    gpu_name = "CPU-only"
    cuda_avail = False
    if HAS_TORCH:
        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "CUDA GPU"

    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "default"),
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
        "catboost": catboost.__version__,
        "fairlearn": getattr(fairlearn, "__version__", "missing") if HAS_FAIRLEARN else "missing",
        "lime": getattr(lime, "__version__", "installed") if HAS_LIME else "missing",
        "shap": getattr(shap, "__version__", "missing") if HAS_SHAP else "missing",
    }
