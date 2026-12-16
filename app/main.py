from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Paths and logging
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "adult_income_model.joblib"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

logger = logging.getLogger("annual_income_api")


# ---------------------------------------------------------------------------
# Request schema
#
# Field aliases match the original Adult dataset column names. Clients may
# send either the Python field names (for example, education_num) or the
# dataset names (for example, education-num).
# ---------------------------------------------------------------------------

NonNegativeInt = Annotated[int, Field(ge=0)]
Category = str | None


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        extra="forbid",
    )

    age: NonNegativeInt
    workclass: Category = None
    fnlwgt: NonNegativeInt
    education: Category = None
    education_num: NonNegativeInt = Field(alias="education-num")
    marital_status: Category = Field(default=None, alias="marital-status")
    occupation: Category = None
    relationship: Category = None
    race: Category = None
    sex: Category = None
    capital_gain: NonNegativeInt = Field(alias="capital-gain")
    capital_loss: NonNegativeInt = Field(alias="capital-loss")
    hours_per_week: NonNegativeInt = Field(alias="hours-per-week")
    native_country: Category = Field(default=None, alias="native-country")

    @field_validator("*", mode="before")
    @classmethod
    def normalize_string_values(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if value in {"", "?"}:
                return None
        return value


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_artifacts() -> tuple[object, object, dict]:
    required_files = [MODEL_PATH, ENCODER_PATH, METADATA_PATH]
    missing_files = [str(path) for path in required_files if not path.is_file()]

    if missing_files:
        raise FileNotFoundError(
            "Model artifacts are missing: "
            + ", ".join(missing_files)
            + ". Train the model first with: python -m train.train_model"
        )

    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    required_metadata = {
        "input_columns",
        "target_classes",
        "positive_class",
        "model_name",
    }
    missing_metadata = required_metadata.difference(metadata)

    if missing_metadata:
        raise ValueError(
            f"Model metadata is missing keys: {sorted(missing_metadata)}"
        )

    if list(label_encoder.classes_) != metadata["target_classes"]:
        raise ValueError(
            "The saved LabelEncoder classes do not match model_metadata.json."
        )

    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ValueError(
            "The loaded pipeline must implement predict() and predict_proba()."
        )

    return model, label_encoder, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model, app.state.label_encoder, app.state.metadata = (
            load_artifacts()
        )
        app.state.model_error = None
        logger.info("Loaded model: %s", app.state.metadata["model_name"])
    except Exception as exc:
        # Keep the API available so /health explains why prediction is
        # unavailable. /predict returns HTTP 503 until artifacts are present.
        app.state.model = None
        app.state.label_encoder = None
        app.state.metadata = None
        app.state.model_error = str(exc)
        logger.exception("Could not load model artifacts")

    yield


app = FastAPI(
    title="Annual Income Prediction API",
    description=(
        "Predicts whether a person's annual income is above $50K "
        "using the UCI Adult Census Income features."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_artifacts(request: Request):
    model = getattr(request.app.state, "model", None)
    label_encoder = getattr(request.app.state, "label_encoder", None)
    metadata = getattr(request.app.state, "metadata", None)

    if model is None or label_encoder is None or metadata is None:
        reason = getattr(
            request.app.state,
            "model_error",
            "Model artifacts have not been loaded.",
        )
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Prediction service is unavailable.",
                "reason": reason,
                "instruction": "Run: python -m train.train_model",
            },
        )

    return model, label_encoder, metadata


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"])
def root():
    return {
        "name": "Annual Income Prediction API",
        "version": app.version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
def health(request: Request):
    model_loaded = getattr(request.app.state, "model", None) is not None

    response = {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }

    if model_loaded:
        response["model_name"] = request.app.state.metadata["model_name"]
    else:
        response["detail"] = getattr(
            request.app.state,
            "model_error",
            "Model artifacts are not loaded.",
        )

    return response


@app.get("/metadata", tags=["General"])
def get_metadata(request: Request):
    _, _, metadata = get_artifacts(request)

    return {
        "model_name": metadata["model_name"],
        "target_column": metadata.get("target_column", "income"),
        "target_classes": metadata["target_classes"],
        "positive_class": metadata["positive_class"],
        "input_columns": metadata["input_columns"],
        "feature_count": metadata.get("feature_count"),
    }


@app.post("/predict", tags=["Prediction"])
def predict(payload: PredictionInput, request: Request):
    model, label_encoder, metadata = get_artifacts(request)

    try:
        # Convert request fields to the exact column names and order used
        # during training. The saved sklearn Pipeline performs imputation
        # and one-hot encoding; do not preprocess features a second time.
        input_data = pd.DataFrame(
            [payload.model_dump(by_alias=True)]
        )

        expected_columns = metadata["input_columns"]
        missing_columns = [
            column
            for column in expected_columns
            if column not in input_data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Request is missing model features: {missing_columns}"
            )

        input_data = input_data[expected_columns]

        encoded_prediction = np.asarray(model.predict(input_data)).reshape(-1)
        if encoded_prediction.size != 1:
            raise ValueError("The model returned an unexpected prediction shape.")

        predicted_label = label_encoder.inverse_transform(
            encoded_prediction.astype(int)
        )[0]

        probabilities = np.asarray(model.predict_proba(input_data))[0]
        model_classes = np.asarray(model.classes_).astype(int)

        if len(probabilities) != len(model_classes):
            raise ValueError("Model probability output is inconsistent.")

        probability_by_label = {
            str(label_encoder.inverse_transform([int(class_id)])[0]): float(prob)
            for class_id, prob in zip(model_classes, probabilities)
        }

        positive_label = metadata["positive_class"]
        positive_probability = probability_by_label.get(positive_label)

        return {
            "prediction": str(predicted_label),
            "prediction_encoded": int(encoded_prediction[0]),
            "is_above_50k": bool(predicted_label == positive_label),
            "positive_class": positive_label,
            "positive_class_probability": positive_probability,
            "confidence": float(np.max(probabilities)),
            "probabilities": probability_by_label,
            "model": metadata["model_name"],
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=422,
            detail=f"Could not generate prediction: {exc}",
        ) from exc
