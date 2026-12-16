#!/usr/bin/env python3
"""Command-line runner for the four-layer telecom retention decision pipeline."""

from __future__ import annotations

import argparse
import gc
import json
import warnings
from pathlib import Path
from typing import Any, Dict

from src.config import ExperimentConfig, collect_environment_info
from src.data_loader import load_cell2cell, load_ibm_telco, load_iranian_churn
from src.pipeline import run_cohort_experiment
from src.reporting import export_outputs

warnings.filterwarnings("ignore")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the profit- and fairness-aware telecom churn retention experiments."
    )
    parser.add_argument("--data-dir", default=None, help="Directory containing dataset CSV or ZIP files.")
    parser.add_argument("--output-dir", default="results", help="Directory to store exported CSV/JSON/PNG outputs.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a lightweight 2-fold verification pass.")
    parser.add_argument("--skip-no-status", action="store_true", help="Skip the Iranian Status ablation cohort.")
    args = parser.parse_args()

    cfg = ExperimentConfig(output_dir=args.output_dir)
    if args.smoke_test:
        cfg.apply_smoke_test()

    env_info = collect_environment_info()
    print("Environment:", json.dumps(env_info))

    bundles = [load_iranian_churn(cfg, drop_status=False, data_dir=args.data_dir)]
    if not args.skip_no_status:
        bundles.append(load_iranian_churn(cfg, drop_status=True, data_dir=args.data_dir))
    bundles.extend([
        load_ibm_telco(cfg, data_dir=args.data_dir),
        load_cell2cell(cfg, data_dir=args.data_dir),
    ])

    all_res: Dict[str, Any] = {}
    for bundle in bundles:
        all_res[bundle.short_name] = run_cohort_experiment(bundle, cfg)
        gc.collect()

    export_outputs(all_res, env_info, Path(cfg.output_dir))


if __name__ == "__main__":
    main()
