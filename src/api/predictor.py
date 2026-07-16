"""
src/api/predictor.py
====================
Prediction service layer — sits between the FastAPI route handlers and the
raw model + preprocessing artifacts.

Design:
  - ModelPredictor is a singleton loaded once at application startup via the
    FastAPI lifespan context manager, not on the first request.  This ensures
    a cold start doesn't penalise the first real user.
  - All preprocessing (imputation + scaling) mirrors the training pipeline
    exactly, preventing train/serve skew.
  - The predictor is intentionally framework-agnostic so it can be unit-tested
    without starting the HTTP server.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.api.schemas import PredictionResult, WaterSample
from src.data.pipeline import (
    FEATURE_COLS,
    load_preprocessing_artifacts,
    preprocess_single_sample,
)
from src.models.loader import load_champion_model
log = logging.getLogger(__name__)

# WHO / EPA advisory thresholds (used for the optional warning message)
_SAFETY_THRESHOLDS = {
    "ph":              (6.5,  8.5),
    "Chloramines":     (0.0,  4.0),
    "Sulfate":         (0.0,  250.0),
    "Conductivity":    (0.0,  400.0),
    "Organic_carbon":  (0.0,  2.0),
    "Trihalomethanes": (0.0,  80.0),
    "Turbidity":       (0.0,  5.0),
}


class ModelPredictor:
    """Wraps the champion model and all preprocessing artifacts.

    Usage
    -----
    predictor = ModelPredictor()
    result    = predictor.predict(water_sample)
    """

    def __init__(self) -> None:
        log.info("Loading preprocessing artifacts …")
        self.imputer, self.scaler, self.feature_names = load_preprocessing_artifacts()

        log.info("Loading champion model …")
        self.model, self.model_name = load_champion_model()

        log.info("ModelPredictor ready. Model = %s", self.model_name)

    def predict(self, sample: WaterSample) -> PredictionResult:
        """Run end-to-end inference for a single water sample.

        Steps
        -----
        1. Convert Pydantic model → plain dict
        2. Impute any None values using the fitted KNNImputer
        3. Scale with the fitted RobustScaler
        4. Call model.predict_proba → extract class probabilities
        5. Derive label, confidence, and optional safety warning
        6. Return a PredictionResult
        """
        raw_dict = sample.to_feature_dict()

        # Preprocess — this mirrors the training pipeline exactly
        X = preprocess_single_sample(
            sample=raw_dict,
            imputer=self.imputer,
            scaler=self.scaler,
            feature_names=self.feature_names,
        )

        # Inference
        proba = self.model.predict_proba(X)[0]   # shape (2,): [P(0), P(1)]
        non_potable_prob = float(proba[0])
        potable_prob     = float(proba[1])

        potable    = potable_prob >= 0.5
        label      = "Potable" if potable else "Not Potable"
        confidence = potable_prob if potable else non_potable_prob

        warning = _build_warning(raw_dict)

        return PredictionResult(
            potable=potable,
            label=label,
            confidence=round(confidence, 4),
            potable_prob=round(potable_prob, 4),
            non_potable_prob=round(non_potable_prob, 4),
            model_name=self.model_name,
            warning=warning,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_warning(raw_dict: dict) -> Optional[str]:
    """Return a human-readable advisory if any reading exceeds safe limits."""
    flagged = []
    for param, (lo, hi) in _SAFETY_THRESHOLDS.items():
        value = raw_dict.get(param)
        if value is not None:
            if value < lo or value > hi:
                flagged.append(f"{param} ({value:.2f} outside {lo}–{hi})")

    if flagged:
        return "⚠️ Parameter(s) outside WHO/EPA safe limits: " + ", ".join(flagged)
    return None
