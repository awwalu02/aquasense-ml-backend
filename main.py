import logging
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Depends, status, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from database import engine, get_db, init_db
import models
import schemas
import services
from ml_inference import ESCInferencePipeline

logger = logging.getLogger("esc_api")

# Initialize Database tables
init_db()

app = FastAPI(
    title="ESC Aquaculture Outbreak Forecasting & Management API",
    description="Production REST API for Enteric Septicemia of Catfish (ESC) outbreak prediction, pond management, observation logging, alerts, and dashboard monitoring.",
    version="2.0.0-transparency",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Environment configuration for CORS
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
if allowed_origins_env:
    origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
else:
    origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://testrundashboard.vercel.app",
        "*"
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if "*" not in origins else ["*"],
    allow_credentials=False if "*" in origins else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load standalone PyTorch ML inference engine
MODEL_PATH = os.getenv("MODEL_PATH", "lstm_outbreak_model.pt")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")
MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "model_config.json")

try:
    pipeline = ESCInferencePipeline(
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH,
        config_path=MODEL_CONFIG_PATH
    )
    print("✔ ESCInferencePipeline loaded successfully into FastAPI application.")
except Exception as e:
    print(f"❌ Failed to load ESCInferencePipeline: {e}")
    pipeline = None


# ============================================================
# HEALTH CHECK ENDPOINTS
# ============================================================
@app.get("/health", response_model=schemas.HealthResponse, summary="Health Check (Legacy)")
@app.get("/api/v1/health", response_model=schemas.HealthResponse, summary="Health Check (v1)")
def health_check():
    if pipeline is None or pipeline.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Inference Engine is not initialized."
        )
    
    return schemas.HealthResponse(
        status="ok",
        inference_engine="loaded",
        model_version=pipeline.config.get("version", "2.0.0-transparency"),
        threshold=pipeline.threshold
    )


# ============================================================
# PREDICT ENDPOINT (LEGACY COMPATIBILITY)
# ============================================================
@app.post("/predict", response_model=schemas.PredictResponse, summary="Generate ESC Outbreak Forecast (Legacy)")
def predict_outbreak(request: schemas.PredictRequest, db: Session = Depends(get_db)):
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Inference Engine is not available."
        )

    payload = request.model_dump()
    try:
        pred_record = services.execute_and_store_prediction(db, pipeline, payload)
        return schemas.PredictResponse(
            pond_id=pred_record.pond_id,
            outbreak_probability=pred_record.outbreak_probability,
            outbreak_prediction=pred_record.outbreak_prediction,
            threshold=pred_record.threshold
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err)
        )
    except Exception as err:
        logger.exception("Error during legacy /predict inference: %s", err)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during model inference."
        )


# ============================================================
# PONDS API (/api/v1/ponds)
# ============================================================
@app.get("/api/v1/ponds", response_model=List[schemas.PondResponse], summary="List Ponds")
def list_ponds(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return services.get_all_ponds(db, skip=skip, limit=limit)

@app.get("/api/v1/ponds/{pond_id}", response_model=schemas.PondResponse, summary="Get Pond Details")
def get_pond(pond_id: str, db: Session = Depends(get_db)):
    pond = services.get_pond_by_id(db, pond_id)
    if not pond:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pond '{pond_id}' not found.")
    return pond

@app.post("/api/v1/ponds", response_model=schemas.PondResponse, status_code=status.HTTP_201_CREATED, summary="Create Pond")
def create_pond_endpoint(pond_in: schemas.PondCreate, db: Session = Depends(get_db)):
    try:
        return services.create_pond(db, pond_in)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

@app.patch("/api/v1/ponds/{pond_id}", response_model=schemas.PondResponse, summary="Update Pond")
def update_pond_endpoint(pond_id: str, pond_in: schemas.PondUpdate, db: Session = Depends(get_db)):
    updated = services.update_pond(db, pond_id, pond_in)
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pond '{pond_id}' not found.")
    return updated

@app.delete("/api/v1/ponds/{pond_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete Pond")
def delete_pond_endpoint(pond_id: str, db: Session = Depends(get_db)):
    deleted = services.delete_pond(db, pond_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pond '{pond_id}' not found.")
    return None


# ============================================================
# OBSERVATIONS API (/api/v1/observations)
# ============================================================
@app.post("/api/v1/observations", response_model=schemas.ObservationResponse, status_code=status.HTTP_201_CREATED, summary="Log Observation")
def create_observation_endpoint(obs_in: schemas.ObservationCreate, db: Session = Depends(get_db)):
    return services.create_observation(db, obs_in)

@app.post("/api/v1/observations/bulk", response_model=List[schemas.ObservationResponse], status_code=status.HTTP_201_CREATED, summary="Bulk Log Observations")
def bulk_create_observations_endpoint(bulk_in: schemas.ObservationBulkCreate, db: Session = Depends(get_db)):
    if not bulk_in.readings:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Readings batch cannot be empty.")
    return services.bulk_create_observations(db, bulk_in)

@app.get("/api/v1/observations", response_model=List[schemas.ObservationResponse], summary="List Observations")
def list_observations(
    pond_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 500,
    order: str = Query("asc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db)
):
    return services.get_observations(db, pond_id=pond_id, date_from=date_from, date_to=date_to, limit=limit, order=order)

@app.get("/api/v1/ponds/{pond_id}/observations", response_model=List[schemas.ObservationResponse], summary="Get Pond Observations")
def get_pond_observations(
    pond_id: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 500,
    order: str = Query("asc", pattern="^(asc|desc)$"),
    db: Session = Depends(get_db)
):
    return services.get_observations(db, pond_id=pond_id, date_from=date_from, date_to=date_to, limit=limit, order=order)


# ============================================================
# PREDICTIONS API (/api/v1/predictions)
# ============================================================
@app.post("/api/v1/predictions", response_model=schemas.PredictionRecordResponse, summary="Generate & Store Prediction")
def generate_prediction_endpoint(req: schemas.PredictPondRequest, db: Session = Depends(get_db)):
    if pipeline is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="ML Inference Engine unavailable.")

    try:
        if req.readings and len(req.readings) == 7:
            payload = {
                "pond_id": req.pond_id,
                "readings": [r.model_dump() for r in req.readings]
            }
            return services.execute_and_store_prediction(db, pipeline, payload)
        else:
            return services.predict_from_db_observations(db, pipeline, req.pond_id)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.exception("Error during /api/v1/predictions inference: %s", e)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An error occurred during prediction processing.")

@app.get("/api/v1/predictions", response_model=List[schemas.PredictionRecordResponse], summary="List Historical Predictions")
def list_predictions(
    pond_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    outbreak_prediction: Optional[int] = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    return services.get_predictions(
        db, pond_id=pond_id, date_from=date_from, date_to=date_to,
        outbreak_prediction=outbreak_prediction, limit=limit
    )

@app.get("/api/v1/predictions/{prediction_id}", response_model=schemas.PredictionRecordResponse, summary="Get Prediction Record")
def get_prediction_record(prediction_id: int, db: Session = Depends(get_db)):
    pred = services.get_prediction_by_id(db, prediction_id)
    if not pred:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Prediction record ID {prediction_id} not found.")
    return pred

@app.get("/api/v1/ponds/{pond_id}/predictions", response_model=List[schemas.PredictionRecordResponse], summary="Get Pond Predictions")
def get_pond_predictions(pond_id: str, limit: int = 100, db: Session = Depends(get_db)):
    return services.get_predictions(db, pond_id=pond_id, limit=limit)

@app.get("/api/v1/ponds/{pond_id}/predictions/latest", response_model=schemas.PredictionRecordResponse, summary="Get Latest Pond Prediction")
def get_latest_pond_prediction(pond_id: str, db: Session = Depends(get_db)):
    pred = services.get_latest_prediction(db, pond_id)
    if not pred:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No predictions found for pond '{pond_id}'.")
    return pred


# ============================================================
# ALERTS API (/api/v1/alerts)
# ============================================================
@app.get("/api/v1/alerts", response_model=List[schemas.AlertResponse], summary="List Alerts")
def list_alerts(
    pond_id: Optional[str] = None,
    is_read: Optional[bool] = None,
    severity: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    return services.get_alerts(db, pond_id=pond_id, is_read=is_read, severity=severity, limit=limit)

@app.patch("/api/v1/alerts/{alert_id}/read", response_model=schemas.AlertResponse, summary="Mark Alert as Read")
def mark_alert_read_endpoint(alert_id: int, db: Session = Depends(get_db)):
    alert = services.mark_alert_read(db, alert_id)
    if not alert:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert ID {alert_id} not found.")
    return alert


# ============================================================
# DASHBOARD APIS (/api/v1/dashboard)
# ============================================================
@app.get("/api/v1/dashboard/summary", response_model=schemas.DashboardSummaryResponse, summary="Dashboard Summary")
def dashboard_summary(db: Session = Depends(get_db)):
    summary_data = services.get_dashboard_summary_data(db)
    return schemas.DashboardSummaryResponse(
        total_ponds=summary_data["total_ponds"],
        active_ponds=summary_data["active_ponds"],
        ponds_with_predictions=summary_data["ponds_with_predictions"],
        outbreak_warning_ponds=summary_data["outbreak_warning_ponds"],
        total_predictions=summary_data["total_predictions"],
        unread_alerts_count=summary_data["unread_alerts_count"],
        latest_alerts=[schemas.AlertResponse.model_validate(a) for a in summary_data["latest_alerts"]]
    )

@app.get("/api/v1/dashboard/monitoring", response_model=schemas.MonitoringSeriesResponse, summary="Dashboard Monitoring Data")
def dashboard_monitoring(
    pond_id: str = Query(..., description="Pond ID to query chart monitoring data for"),
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    db: Session = Depends(get_db)
):
    observations = services.get_observations(db, pond_id=pond_id, date_from=date_from, date_to=date_to, limit=500)
    series_points = [
        schemas.MonitoringSeriesPoint(
            date=obs.date,
            temperature_c=obs.temperature_c,
            dissolved_oxygen_mg_l=obs.dissolved_oxygen_mg_l,
            ph=obs.ph,
            ammonia_mg_l=obs.ammonia_mg_l,
            transparency_cm=obs.transparency_cm,
            feeding_score=obs.feeding_score,
            abnormal_behavior=obs.abnormal_behavior
        )
        for obs in observations
    ]
    return schemas.MonitoringSeriesResponse(pond_id=pond_id, series=series_points)

@app.get("/api/v1/dashboard/forecast", response_model=schemas.ForecastSeriesResponse, summary="Dashboard Forecast Data")
def dashboard_forecast(
    pond_id: Optional[str] = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    predictions = services.get_predictions(db, pond_id=pond_id, limit=limit)
    points = [
        schemas.ForecastSeriesPoint(
            prediction_id=p.id,
            pond_id=p.pond_id,
            prediction_date=p.prediction_date,
            outbreak_probability=p.outbreak_probability,
            outbreak_prediction=p.outbreak_prediction,
            threshold=p.threshold,
            model_version=p.model_version
        )
        for p in predictions
    ]
    return schemas.ForecastSeriesResponse(pond_id=pond_id, forecasts=points)
