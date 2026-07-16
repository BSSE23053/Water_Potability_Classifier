"""
src/models/loader.py
====================
Lightweight model-loading utility used by the API at runtime.

Deliberately kept FREE of training-only dependencies (optuna, shap,
matplotlib, seaborn) so it can be imported inside the lean Docker API
image that only installs requirements-api.txt.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Tuple

import joblib

from src.data.pipeline import ARTIFACTS_DIR

log = logging.getLogger(__name__)


def load_champion_model() -> Tuple[Any, str]:
    """Load the serialised champion model from disk.

    Returns
    -------
    model : fitted sklearn-compatible estimator
    name  : human-readable model name (e.g. "XGBoost")
    """
    model_path = ARTIFACTS_DIR / "champion_model.joblib"
    meta_path  = ARTIFACTS_DIR / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Champion model not found at {model_path}. "
            "Run 'python -m scripts.train' locally first, then restart the container."
        )

    model = joblib.load(model_path)
    meta  = json.loads(meta_path.read_text())
    name  = meta["champion_name"]

    log.info("Loaded champion model: %s (CV AUC = %.4f)", name, meta["champion_cv_auc"])
    return model, name
