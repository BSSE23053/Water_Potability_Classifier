"""
src/models/trainer.py
=====================
Champion model selection with Optuna-powered hyperparameter tuning.

CUDA fix (Windows, XGBoost 2.x)
────────────────────────────────
The XGBoost wheel shipped on PyPI for Windows is compiled with full CUDA
support. On machines without a compatible NVIDIA GPU, the CUDA runtime
throws errors (cudaError 2 / 46) when XGBoost tries to initialise a GPU
context — even when device="cpu" is set — because the initialisation happens
inside forked subprocesses spawned by sklearn's cross_val_score(n_jobs=-1),
*before* the device parameter is consulted.

Two complementary fixes are applied here:

  1. os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
     This is set at module import time, BEFORE xgboost is imported.
     Setting it to "-1" makes CUDA report "no devices found" to every
     library in the process tree, including child processes forked later.
     It is the OS-level equivalent of unplugging the GPU and is the
     recommended solution in the XGBoost issue tracker for CPU-only hosts.

  2. cross_val_score(..., n_jobs=1) for XGBoost only.
     Even with CUDA hidden, running parallel folds via joblib's "loky"
     backend on Windows can still resurrect CUDA context errors because
     loky uses spawn (not fork) and each fresh worker re-imports xgboost.
     Using n_jobs=1 runs all folds sequentially in the main process where
     CUDA_VISIBLE_DEVICES is already set, fully avoiding the issue.
     Training time impact is minimal: 5 sequential XGBoost folds on
     ~2,000 rows take < 60 s total.
"""

from __future__ import annotations

# ── CUDA guard — must be set BEFORE xgboost is imported ──────────────────────
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")   # hide all GPUs
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import time
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data.pipeline import ARTIFACTS_DIR

# ── Logging ───────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Tuning budget ─────────────────────────────────────────────────────────────
N_TRIALS    = 40
CV_FOLDS    = 5
RANDOM_SEED = 42
SCORING     = "roc_auc"


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective functions
# ─────────────────────────────────────────────────────────────────────────────

def _rf_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    """Optuna objective for RandomForestClassifier."""
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":         trial.suggest_int("max_depth", 4, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "class_weight":      "balanced",
        "random_state":      RANDOM_SEED,
        "n_jobs":            -1,
    }
    model = RandomForestClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return scores.mean()


def _xgb_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    """Optuna objective for XGBClassifier."""
    neg, pos = np.bincount(y)

    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 12),
        "learning_rate":    trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": neg / pos,
        "device":           "cpu",
        "n_jobs":           1,
        "random_state":     RANDOM_SEED,
    }
    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return scores.mean()


def _lgbm_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    """Optuna objective for LGBMClassifier."""
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":         trial.suggest_int("max_depth", 3, 12),
        "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
        "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "is_unbalance":      True,
        "verbose":           -1,
        "random_state":      RANDOM_SEED,
        "n_jobs":            -1,
    }
    model = LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    return scores.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

_OBJECTIVES = {
    "RandomForest": _rf_objective,
    "XGBoost":      _xgb_objective,
    "LightGBM":     _lgbm_objective,
}

_MODEL_CONSTRUCTORS = {
    "RandomForest": RandomForestClassifier,
    "XGBoost":      XGBClassifier,
    "LightGBM":     LGBMClassifier,
}


def run_tuning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
) -> Tuple[Any, str, Dict]:
    """Run Optuna studies for all three model families and return the champion."""
    study_summary: Dict[str, Any] = {}
    best_models:   Dict[str, Any] = {}

    for model_name, objective_fn in _OBJECTIVES.items():
        log.info("── Tuning %s (%d trials) ──", model_name, n_trials)
        t0 = time.perf_counter()

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
            study_name=f"water_potability_{model_name.lower()}",
        )
        study.optimize(
            lambda trial, fn=objective_fn: fn(trial, X_train, y_train),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        elapsed     = time.perf_counter() - t0
        best_auc    = study.best_value
        best_params = study.best_params

        log.info(
            "%s — best CV AUC: %.4f  (%.1fs, %d trials)",
            model_name, best_auc, elapsed, len(study.trials),
        )

        constructor = _MODEL_CONSTRUCTORS[model_name]
        extra: Dict = {}

        if model_name == "XGBoost":
            neg, pos = np.bincount(y_train)
            extra = {
                "scale_pos_weight": neg / pos,
                "device":           "cpu",
                "n_jobs":           -1,
                "random_state":     RANDOM_SEED,
            }
        elif model_name == "LightGBM":
            extra = {
                "is_unbalance": True,
                "verbose":      -1,
                "random_state": RANDOM_SEED,
                "n_jobs":       -1,
            }
        elif model_name == "RandomForest":
            extra = {
                "class_weight": "balanced",
                "random_state": RANDOM_SEED,
                "n_jobs":       -1,
            }

        fitted_model = constructor(**{**best_params, **extra})
        fitted_model.fit(X_train, y_train)

        study_summary[model_name] = {
            "cv_auc":      round(best_auc, 5),
            "best_params": best_params,
            "n_trials":    len(study.trials),
            "elapsed_sec": round(elapsed, 1),
        }
        best_models[model_name] = (fitted_model, best_auc)

    champion_name  = max(best_models, key=lambda k: best_models[k][1])
    champion_model = best_models[champion_name][0]
    log.info("🏆 Champion: %s  (CV AUC = %.4f)", champion_name, best_models[champion_name][1])

    _save_champion(champion_model, champion_name, study_summary)
    return champion_model, champion_name, study_summary


def load_champion_model() -> Tuple[Any, str]:
    """Load the serialised champion model from disk."""
    model = joblib.load(ARTIFACTS_DIR / "champion_model.joblib")
    meta  = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text())
    name  = meta["champion_name"]
    log.info("Loaded champion model: %s (CV AUC = %.4f)", name, meta["champion_cv_auc"])
    return model, name


def _save_champion(model: Any, name: str, summary: Dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / "champion_model.joblib")
    metadata = {
        "champion_name":   name,
        "champion_cv_auc": summary[name]["cv_auc"],
        "champion_params": summary[name]["best_params"],
        "all_models":      summary,
    }
    (ARTIFACTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    log.info("Champion model + metadata saved to %s", ARTIFACTS_DIR)