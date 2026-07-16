"""
src/models/evaluator.py
=======================
Model evaluation and SHAP explainability module.

What this module produces
─────────────────────────
1. Console classification report (precision / recall / F1 / support)
2. Confusion matrix heatmap   → artifacts/plots/confusion_matrix.png
3. ROC-AUC curve              → artifacts/plots/roc_curve.png
4. SHAP summary bar chart     → artifacts/plots/shap_summary.png
   Ranks features by mean |SHAP value| across the test set.
   This directly answers: "Which chemical parameters most influence a
   non-potable classification?"

Why SHAP over standard feature importances?
  - Tree-based importances (Gini / gain) are biased toward high-cardinality
    continuous features.
  - SHAP values are individually attributable: each value is the marginal
    contribution of that feature for that specific prediction.
  - The bar chart shows the globally most impactful features; the beeswarm
    (optional) shows their directional effect.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.data.pipeline import ARTIFACTS_DIR, FEATURE_COLS

log = logging.getLogger(__name__)

PLOTS_DIR = ARTIFACTS_DIR / "plots"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_and_explain(
    model:         Any,
    champion_name: str,
    X_test:        np.ndarray,
    y_test:        np.ndarray,
    feature_names: List[str] = FEATURE_COLS,
) -> dict:
    """Run full evaluation suite and generate all diagnostic plots.

    Parameters
    ----------
    model          : fitted scikit-learn–compatible estimator
    champion_name  : human-readable model name (used in plot titles)
    X_test, y_test : held-out test data (never seen during training/tuning)
    feature_names  : ordered list matching columns in X_test

    Returns
    -------
    metrics : dict with keys test_auc, accuracy, precision, recall, f1
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]  # P(potable=1)

    test_auc    = roc_auc_score(y_test, y_prob)
    report_dict = _print_report(y_test, y_pred, y_prob, champion_name)

    _plot_confusion_matrix(y_test, y_pred, champion_name)
    _plot_roc_curve(y_test, y_prob, test_auc, champion_name)
    _plot_shap_summary(model, X_test, feature_names, champion_name)

    metrics = {
        "test_auc":  round(test_auc, 4),
        "accuracy":  round(report_dict["accuracy"], 4),
        "precision": round(report_dict["weighted avg"]["precision"], 4),
        "recall":    round(report_dict["weighted avg"]["recall"], 4),
        "f1":        round(report_dict["weighted avg"]["f1-score"], 4),
    }

    # Save metrics alongside model metadata
    import json
    metrics_path = ARTIFACTS_DIR / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    log.info("Evaluation metrics: %s", metrics)
    log.info("Plots saved to %s", PLOTS_DIR)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_report(
    y_true:       np.ndarray,
    y_pred:       np.ndarray,
    y_prob:       np.ndarray,
    model_name:   str,
) -> dict:
    """Print classification report and return it as a dict."""
    import sklearn.metrics as skm

    print("\n" + "=" * 60)
    print(f"  Evaluation — {model_name}")
    print("=" * 60)
    print(f"  Test ROC-AUC : {roc_auc_score(y_true, y_prob):.4f}")
    print("\n" + classification_report(
        y_true, y_pred,
        target_names=["Non-Potable (0)", "Potable (1)"],
        digits=4,
    ))
    return skm.classification_report(y_true, y_pred, output_dict=True)


def _plot_confusion_matrix(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    model_name: str,
) -> None:
    """Save a normalised confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=["Non-Potable", "Potable"],
        yticklabels=["Non-Potable", "Potable"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    log.info("Saved confusion_matrix.png")


def _plot_roc_curve(
    y_true:     np.ndarray,
    y_prob:     np.ndarray,
    auc:        float,
    model_name: str,
) -> None:
    """Save a ROC curve with AUC annotation."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#2563EB", label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#2563EB")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13, pad=12)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)
    log.info("Saved roc_curve.png")


def _plot_shap_summary(model, X_test, feature_names, champion_name):
    """Generates and saves the SHAP summary plot."""
    import shap
    import matplotlib.pyplot as plt
    import os

    log.info(f"Computing SHAP values for {champion_name} (this may take a moment) ...")
    
    # Initialize the explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Handle multi-class output (Random Forest) vs single output (XGBoost)
    if isinstance(shap_values, list):
        # Index 1 corresponds to the 'Potable' class probabilities
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values

    # Generate the plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_to_plot, X_test, feature_names=feature_names, show=False)
    
    # Save it
    os.makedirs(os.getenv("ARTIFACTS_DIR", "./artifacts/plots"), exist_ok=True)
    plot_path = os.path.join(os.getenv("ARTIFACTS_DIR", "./artifacts/plots"), "shap_summary.png")
    plt.savefig(plot_path, bbox_inches="tight", dpi=300)
    plt.close()
    
    log.info(f"Saved {plot_path}")