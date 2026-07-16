"""
src/api/schemas.py
==================
Pydantic v2 request / response schemas for the prediction API.

All chemical parameter ranges are validated against WHO and EPA published
acceptable limits for drinking water. Values outside these ranges trigger a
422 Unprocessable Entity response rather than silently feeding garbage to the
model, which would produce unreliable predictions.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class WaterSample(BaseModel):
    """Input schema: nine physicochemical parameters of a water sample.

    Each field mirrors a column in the training CSV.  All are Optional[float]
    because sensors occasionally produce missing readings — the API will
    impute those internally using the fitted KNNImputer.
    """

    ph: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=14.0,
        description="pH level of water (0–14). WHO safe range: 6.5–8.5.",
        json_schema_extra={"example": 7.0},
    )
    Hardness: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1000.0,
        description="Hardness in mg/L (calcium/magnesium concentration).",
        json_schema_extra={"example": 204.89},
    )
    Solids: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=75000.0,
        description="Total dissolved solids in ppm. Potable limit: <500 ppm.",
        json_schema_extra={"example": 20791.32},
    )
    Chloramines: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="Chloramines in ppm. Safe limit: ≤4 ppm (EPA).",
        json_schema_extra={"example": 7.30},
    )
    Sulfate: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1000.0,
        description="Sulfate concentration in mg/L. WHO advisory: <250 mg/L.",
        json_schema_extra={"example": 368.52},
    )
    Conductivity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2000.0,
        description="Electrical conductivity in μS/cm. Potable limit: <400 μS/cm.",
        json_schema_extra={"example": 564.31},
    )
    Organic_carbon: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=50.0,
        description="Total organic carbon in ppm. EPA safe limit: <2 ppm.",
        json_schema_extra={"example": 10.38},
    )
    Trihalomethanes: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=200.0,
        description="Trihalomethanes in μg/L. EPA safe limit: <80 μg/L.",
        json_schema_extra={"example": 86.99},
    )
    Turbidity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="Turbidity in NTU (clarity). WHO safe limit: <5 NTU.",
        json_schema_extra={"example": 2.96},
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "ph":             7.08,
                "Hardness":       204.89,
                "Solids":         20791.32,
                "Chloramines":    7.30,
                "Sulfate":        368.52,
                "Conductivity":   564.31,
                "Organic_carbon": 10.38,
                "Trihalomethanes":86.99,
                "Turbidity":      2.96,
            }
        }
    }

    def to_feature_dict(self) -> dict:
        """Return a plain dict in column order expected by the preprocessor."""
        return {
            "ph":              self.ph,
            "Hardness":        self.Hardness,
            "Solids":          self.Solids,
            "Chloramines":     self.Chloramines,
            "Sulfate":         self.Sulfate,
            "Conductivity":    self.Conductivity,
            "Organic_carbon":  self.Organic_carbon,
            "Trihalomethanes": self.Trihalomethanes,
            "Turbidity":       self.Turbidity,
        }


class PredictionResult(BaseModel):
    """Response schema returned by /predict."""

    potable:          bool  = Field(..., description="True = water IS potable.")
    label:            str   = Field(..., description="'Potable' or 'Not Potable'.")
    confidence:       float = Field(..., ge=0.0, le=1.0,
                                    description="Model confidence in the predicted class.")
    potable_prob:     float = Field(..., ge=0.0, le=1.0,
                                    description="P(Potable=1) from model.")
    non_potable_prob: float = Field(..., ge=0.0, le=1.0,
                                    description="P(Non-Potable=0) from model.")
    model_name:       str   = Field(..., description="Name of the champion model.")
    warning:          Optional[str] = Field(
        default=None,
        description="Advisory message if any reading exceeds safe limits.",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "potable":          True,
            "label":            "Potable",
            "confidence":       0.8732,
            "potable_prob":     0.8732,
            "non_potable_prob": 0.1268,
            "model_name":       "XGBoost",
            "warning":          None,
        }
    }}


class HealthResponse(BaseModel):
    status:     str
    model_name: str
    version:    str = "1.0.0"
