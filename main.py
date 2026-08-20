from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import os
import sys

# Import existing inference pipeline without modifying or duplicating ML logic
from ml_inference import ESCInferencePipeline

app = FastAPI(
    title="ESC Outbreak Forecasting ML Inference API",
    description="Standalone REST API exposing PyTorch OutbreakLSTM model for Enteric Septicemia of Catfish (ESC) outbreak prediction.",
    version="1.0.0"
)

# CORS Configuration for local Next.js frontend development and production deployments
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://testrundashboard.vercel.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize standalone inference engine
try:
    pipeline = ESCInferencePipeline(
        model_path="lstm_outbreak_model.pt",
        scaler_path="scaler.pkl",
        config_path="model_config.json"
    )
    print("✔ ESCInferencePipeline loaded successfully into FastAPI application.")
except Exception as e:
    print(f"❌ Failed to load ESCInferencePipeline: {e}")
    pipeline = None



# Pydantic Schemas for Input Validation
class DailyReading(BaseModel):
    date: str = Field(..., description="Date of reading in YYYY-MM-DD format", example="2026-08-01")
    temperature_c: float = Field(..., description="Water temperature in degrees Celsius", example=29.4)
    dissolved_oxygen_mg_l: float = Field(..., description="Dissolved oxygen in mg/L", example=4.6)
    ph: float = Field(..., description="pH level of pond water", example=6.9)
    ammonia_mg_l: float = Field(..., description="Ammonia level in mg/L", example=0.05)
    turbidity_ntu: float = Field(..., description="Turbidity in NTU", example=32.4)
    feeding_score: float = Field(..., description="Feeding score (0.0 to 1.0)", example=0.98)
    abnormal_behavior: int = Field(..., description="Abnormal behavior score (0 or 1)", example=0)

class PredictRequest(BaseModel):
    pond_id: str = Field(..., description="Unique Identifier of the catfish pond", example="Pond_A03")
    readings: List[DailyReading] = Field(..., description="Exactly 7 daily readings in chronological order")

class PredictResponse(BaseModel):
    pond_id: str
    outbreak_probability: float
    outbreak_prediction: int
    threshold: float

class HealthResponse(BaseModel):
    status: str
    inference_engine: str
    model_version: str
    threshold: float


@app.get("/health", response_model=HealthResponse, summary="Health Check")
def health_check():
    """
    Health check endpoint verifying that the API is running
    and the underlying ML inference engine & artifacts are ready.
    """
    if pipeline is None or pipeline.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Inference Engine is not initialized."
        )
    
    return HealthResponse(
        status="ok",
        inference_engine="loaded",
        model_version=pipeline.config.get("version", "1.0.0"),
        threshold=pipeline.threshold
    )


@app.post("/predict", response_model=PredictResponse, summary="Generate ESC Outbreak Forecast")
def predict_outbreak(request: PredictRequest):
    """
    Accepts 7 chronological daily readings for a pond and returns
    the forecasted ESC outbreak probability and binary prediction (threshold 0.50).
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Inference Engine is not available."
        )

    # Convert Pydantic request object to dict for ml_inference pipeline validation & prediction
    payload = request.model_dump()

    try:
        # Calls the existing standalone inference pipeline directly
        result = pipeline.predict(payload)
        return PredictResponse(**result)
    except ValueError as val_err:
        # Clean HTTP 400 error response without exposing internal stack trace
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err)
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during model inference."
        )
