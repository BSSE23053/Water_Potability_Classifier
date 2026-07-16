"""
src/api/main.py
===============
FastAPI application — async REST API for the Water Potability Classifier.

Endpoints
─────────
GET  /         → redirect to /docs
GET  /health   → liveness probe (used by Docker HEALTHCHECK and AWS ALB)
POST /predict  → accept a WaterSample JSON body, return PredictionResult

Architecture notes:
  - The ModelPredictor singleton is loaded during the lifespan startup event,
    not lazily on the first request, so there is no cold-start penalty for users.
  - CORS is configured to allow all origins in development. For production,
    replace allow_origins=["*"] with your specific frontend domain.
  - The /predict route is async but the model.predict_proba() call is CPU-bound
    and synchronous.  For high-QPS production use, wrap it in
    asyncio.get_event_loop().run_in_executor() with a ProcessPoolExecutor.
    For this project's scale, the current approach is fine.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.predictor import ModelPredictor
from src.api.schemas import HealthResponse, PredictionResult, WaterSample

log = logging.getLogger(__name__)

# ── Application state ─────────────────────────────────────────────────────────
# We store the predictor in the FastAPI application state so route handlers can
# access it without a global variable or a dependency-injection function.
class AppState:
    predictor: ModelPredictor


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Load heavyweight model artifacts once at startup."""
    log.info("Loading model artifacts …")
    app.state.predictor = ModelPredictor()
    log.info("API ready. Visit /docs for the interactive Swagger UI.")
    yield
    # Teardown (graceful shutdown hook)
    log.info("API shutting down.")


# ── App instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="💧 Water Potability Classifier API",
    description=(
        "Predicts whether a water sample is safe for human consumption based on "
        "nine physicochemical parameters.  Powered by an Optuna-tuned champion "
        "model (XGBoost / LightGBM / RandomForest) with SHAP explainability."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
# Allows the frontend (served on a different port in development, or from the
# same container in production) to call the API without browser CORS errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # TODO: restrict to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount frontend static files ───────────────────────────────────────────────
# The frontend/ directory is served at / so the single-page app is accessible
# at http://localhost:8000 alongside the API.
import os
_frontend_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "frontend",
)
if os.path.isdir(_frontend_dir):
    app.mount("/static", StaticFiles(directory=_frontend_dir), name="static")


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Serve the frontend HTML app at the root URL."""
    frontend_html = os.path.join(_frontend_dir, "index.html")
    if os.path.isfile(frontend_html):
        return FileResponse(frontend_html, media_type="text/html")
    # Fall back to API docs if the frontend isn't present
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    tags=["Infrastructure"],
)
async def health(request: Request):
    """Returns 200 OK with model name when the service is healthy.
    
    Used by Docker HEALTHCHECK, AWS ALB health checks, and Kubernetes probes.
    """
    return HealthResponse(
        status="ok",
        model_name=request.app.state.predictor.model_name,
    )


@app.post(
    "/predict",
    response_model=PredictionResult,
    summary="Predict water potability",
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict(sample: WaterSample, request: Request) -> PredictionResult:
    """Classify a water sample as **Potable** or **Not Potable**.

    ### Request body
    All nine physicochemical parameters are optional (`null` triggers KNN
    imputation). However, more complete inputs yield more reliable predictions.

    ### Response
    - `potable`         — boolean verdict
    - `label`           — human-readable "Potable" / "Not Potable"
    - `confidence`      — model confidence in the predicted class (0–1)
    - `potable_prob`    — raw P(potable=1) probability
    - `non_potable_prob`— raw P(non-potable=0) probability
    - `model_name`      — name of the champion model used
    - `warning`         — optional advisory if any reading exceeds WHO/EPA limits
    """
    try:
        result = request.app.state.predictor.predict(sample)
        return result
    except Exception as exc:
        log.exception("Prediction failed for sample: %s", sample)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc
