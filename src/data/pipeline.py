"""
src/data/pipeline.py
====================
Data ingestion and preprocessing pipeline for the Water Potability Classifier.

Design decisions:
  - KNNImputer (k=5) instead of mean/median fill.  Water quality features are
    spatially correlated (e.g. ph and Hardness co-vary), so borrowing signal
    from the k nearest complete samples produces more realistic imputations.
  - RobustScaler instead of StandardScaler.  Chemical sensor readings often
    contain extreme outliers; RobustScaler uses the IQR rather than std-dev
    so outliers do not distort the scale.
  - All preprocessing objects are fitted only on the training split, then
    applied to the test split — no data leakage.
  - Fitted transformers are persisted to disk so the API can reload them
    without touching any training data at inference time.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_URL = "https://raw.githubusercontent.com/fenago/datasets/main/water_potability.csv"

# Feature columns in the dataset (all nine physicochemical parameters)
FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COL = "Potability"

# Reproducible split
RANDOM_SEED = 42
TEST_SIZE = 0.20

# Default artifact directory (overridable via ARTIFACTS_DIR env variable)
_DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(_DEFAULT_ARTIFACTS)))


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def load_raw_data(url: str = DATA_URL) -> pd.DataFrame:
    """Load the water potability dataset.
    
    Checks for a local copy at /data/water_potability.csv first. 
    If not found, attempts to download and cache it.
    """
    # 1. Define the professional path (root/data/)
    root_data_path = Path(__file__).resolve().parents[2] / "data" / "water_potability.csv"
    
    # 2. Check if the file exists in the new 'data' folder
    if root_data_path.exists():
        log.info("Loading dataset from professional data directory: %s", root_data_path)
        df = pd.read_csv(root_data_path)
    else:
        # Fallback: Download if the root/data/ file is missing
        log.warning("Local data not found at %s. Attempting download...", root_data_path)
        try:
            root_data_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.read_csv(url)
            df.to_csv(root_data_path, index=False)
            log.info("Dataset downloaded and saved to %s", root_data_path)
        except Exception as exc:
            raise FileNotFoundError(f"Could not load data from URL or local path: {exc}")

    _validate_schema(df)
    return df

def build_preprocessing_pipeline(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Impute, scale, split, and persist all preprocessing artifacts.

    Returns
    -------
    X_train, X_test : np.ndarray  — scaled feature matrices
    y_train, y_test : np.ndarray  — integer target vectors (0 / 1)

    Side effects
    ------------
    Saves the following files to ARTIFACTS_DIR:
      • imputer.joblib  — fitted KNNImputer
      • scaler.joblib   — fitted RobustScaler
      • feature_names.joblib — ordered list of feature column names
    """
    log.info("Starting preprocessing pipeline …")

    # 1. Separate features and target
    X_raw = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].values.astype(int)

    log.info(
        "Class balance — Potable: %d (%.1f%%)  |  Non-potable: %d (%.1f%%)",
        y.sum(), 100 * y.mean(),
        len(y) - y.sum(), 100 * (1 - y.mean()),
    )

    # 2. Train / test split — stratify to preserve class ratio
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    log.info(
        "Split: %d train rows / %d test rows (%.0f%% / %.0f%%)",
        len(X_train_raw), len(X_test_raw),
        100 * (1 - TEST_SIZE), 100 * TEST_SIZE,
    )

    # 3. KNN imputation — fit ONLY on training data
    log.info("Fitting KNNImputer (k=5) on training data …")
    imputer = KNNImputer(n_neighbors=5, weights="distance")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_test_imp  = imputer.transform(X_test_raw)

    missing_train = X_raw.loc[X_train_raw.index].isnull().sum().sum()
    log.info("Imputed %d missing values across all features.", missing_train)

    # 4. Robust scaling — fit ONLY on training data
    log.info("Fitting RobustScaler on training data …")
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_imp)
    X_test  = scaler.transform(X_test_imp)

    # 5. Persist preprocessing artifacts
    _persist_artifacts(imputer, scaler)

    log.info("Preprocessing complete. X_train shape: %s", X_train.shape)
    return X_train, X_test, y_train, y_test


def load_preprocessing_artifacts() -> Tuple[KNNImputer, RobustScaler, list]:
    """Load persisted imputer, scaler, and feature names from disk.

    Used at API inference time — no training data needed.
    """
    imputer      = joblib.load(ARTIFACTS_DIR / "imputer.joblib")
    scaler       = joblib.load(ARTIFACTS_DIR / "scaler.joblib")
    feature_names = joblib.load(ARTIFACTS_DIR / "feature_names.joblib")
    return imputer, scaler, feature_names


def preprocess_single_sample(
    sample: dict,
    imputer: KNNImputer,
    scaler: RobustScaler,
    feature_names: list,
) -> np.ndarray:
    """Transform a single dict of raw chemical readings into a scaled vector.

    Parameters
    ----------
    sample : dict  — keys must match FEATURE_COLS
    Returns a 2-D array of shape (1, n_features) ready for model.predict_proba
    """
    df_sample = pd.DataFrame([sample])[feature_names]
    imp = imputer.transform(df_sample)
    scaled = scaler.transform(imp)
    return scaled


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if any expected column is missing from *df*."""
    expected = set(FEATURE_COLS + [TARGET_COL])
    missing  = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )
    log.info(
        "Schema OK — %d rows × %d columns. Missing rate: %.2f%%",
        len(df), len(df.columns),
        100 * df.isnull().mean().mean(),
    )


def _persist_artifacts(imputer: KNNImputer, scaler: RobustScaler) -> None:
    """Serialise fitted transformers to ARTIFACTS_DIR."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, ARTIFACTS_DIR / "imputer.joblib")
    joblib.dump(scaler,  ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(FEATURE_COLS, ARTIFACTS_DIR / "feature_names.joblib")
    log.info("Preprocessing artifacts saved to %s", ARTIFACTS_DIR)
