#!/usr/bin/env python3
"""
scripts/train.py
================
End-to-end training entry point.

Run from the project root:
  python -m scripts.train
  # or
  python scripts/train.py

What it does:
  1. Downloads and caches the raw CSV
  2. Runs KNN imputation + RobustScaler, saves transformers
  3. Runs Optuna studies for RF / XGBoost / LightGBM
  4. Saves champion model, metadata, and evaluation metrics
  5. Generates confusion matrix, ROC curve, and SHAP plots

Environment variables (all optional):
  ARTIFACTS_DIR  — override default ./artifacts
  N_TRIALS       — Optuna trial budget per model (default 40)
"""

import logging
import os
import sys

# Allow running as `python scripts/train.py` from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.pipeline import build_preprocessing_pipeline, load_raw_data
from src.models.evaluator import evaluate_and_explain
from src.models.trainer import run_tuning, N_TRIALS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("train")


def main() -> None:
    n_trials = int(os.getenv("N_TRIALS", str(N_TRIALS)))
    log.info("╔══════════════════════════════════════════════╗")
    log.info("║   Water Potability Classifier — Training     ║")
    log.info("╚══════════════════════════════════════════════╝")

    # ── Step 1: Ingest ───────────────────────────────────────────────────────
    log.info("Step 1/4 — Data ingestion")
    df = load_raw_data()
    log.info("Loaded %d samples, %d features", len(df), len(df.columns) - 1)

    # ── Step 2: Preprocess ───────────────────────────────────────────────────
    log.info("Step 2/4 — Preprocessing (KNN impute + RobustScale)")
    X_train, X_test, y_train, y_test = build_preprocessing_pipeline(df)

    # ── Step 3: Tune & select champion ───────────────────────────────────────
    log.info("Step 3/4 — Hyperparameter tuning (%d trials per model)", n_trials)
    champion_model, champion_name, summary = run_tuning(X_train, y_train, n_trials)

    log.info("Tuning summary:")
    for name, info in summary.items():
        log.info("  %-14s  CV AUC = %.4f  (%d trials)", name, info["cv_auc"], info["n_trials"])

    # ── Step 4: Evaluate & explain ───────────────────────────────────────────
    log.info("Step 4/4 — Evaluation + SHAP explainability")
    metrics = evaluate_and_explain(
        model=champion_model,
        champion_name=champion_name,
        X_test=X_test,
        y_test=y_test,
    )

    log.info("╔══════════════════════════════════════════════╗")
    log.info("║               Training Complete              ║")
    log.info("╠══════════════════════════════════════════════╣")
    log.info("║  Champion  : %-32s║", champion_name)
    log.info("║  Test AUC  : %-32s║", f"{metrics['test_auc']:.4f}")
    log.info("║  F1-Score  : %-32s║", f"{metrics['f1']:.4f}")
    log.info("║  Recall    : %-32s║", f"{metrics['recall']:.4f}")
    log.info("╚══════════════════════════════════════════════╝")
    log.info("All artifacts saved to: %s", os.getenv("ARTIFACTS_DIR", "./artifacts"))


if __name__ == "__main__":
    main()
