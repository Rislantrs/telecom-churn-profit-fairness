"""Paired bootstrap confidence intervals and 5-fold Nadeau-Bengio t-tests (Section 2.5)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(diff: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Paired customer-level bootstrap mean difference and 95% interval."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array(
        [diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)], dtype=np.float64
    )
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def nadeau_bengio_ttest(diffs: np.ndarray, test_frac: float = 0.20) -> Tuple[float, float]:
    """Five-fold Nadeau-Bengio variance-corrected paired t-test."""
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    if k < 2:
        return float("nan"), float("nan")
    s2 = float(np.var(d, ddof=1))
    if s2 <= 1e-18:
        return (0.0, 1.0) if abs(d.mean()) < 1e-12 else (float("inf"), 0.0)
    se = math.sqrt((1.0 / k + test_frac / (1.0 - test_frac)) * s2)
    t_stat = float(d.mean() / se)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))
    return t_stat, p_val
