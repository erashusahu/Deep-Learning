import json
import os
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_PATH = MODEL_DIR / "churn_mlp_model.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "churn_preprocessor.pkl"
FEATURES_PATH = MODEL_DIR / "feature_columns.json"
DEFAULT_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", 0.5))


def _load_artifacts():
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists() or not FEATURES_PATH.exists():
        missing = [
            path.name
            for path in (MODEL_PATH, PREPROCESSOR_PATH, FEATURES_PATH)
            if not path.exists()
        ]
        raise RuntimeError(
            "Missing model artifacts. Please run training first. Missing: "
            + ", ".join(missing)
        )

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    with open(FEATURES_PATH, "r", encoding="utf-8") as fp:
        feature_columns = json.load(fp)

    return model, preprocessor, feature_columns


model, preprocessor, feature_columns = _load_artifacts()
app = FastAPI(title="Churn Prediction API", version="1.0.0")


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionRequest(BaseModel):
    customers: List[CustomerFeatures]
    threshold: float = Field(DEFAULT_THRESHOLD, ge=0, le=1)


class PredictionResponse(BaseModel):
    predictions: List[float]
    classes: List[int]


def _prepare_dataframe(request: PredictionRequest) -> pd.DataFrame:
    data = [customer.model_dump() for customer in request.customers]
    df = pd.DataFrame(data)
    missing_cols = set(feature_columns) - set(df.columns)
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing_cols}")

    df = df[feature_columns]
    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if df[numeric_cols].isnull().any().any():
        raise HTTPException(status_code=400, detail="Numeric columns contain invalid values")
    return df


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not request.customers:
        raise HTTPException(status_code=400, detail="No customer payload provided")

    df = _prepare_dataframe(request)
    transformed = preprocessor.transform(df)
    if not isinstance(transformed, np.ndarray):
        transformed = transformed.toarray()

    probs = model.predict_proba(transformed)[:, 1].tolist()
    classes = [int(prob >= request.threshold) for prob in probs]

    return PredictionResponse(predictions=probs, classes=classes)
