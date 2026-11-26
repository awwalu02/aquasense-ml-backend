import json
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_

from models import PondModel, ObservationModel, PredictionModel, AlertModel
from schemas import (
    PondCreate, PondUpdate, DailyReading, ObservationCreate,
    ObservationBulkCreate, PredictRequest
)
from ml_inference import ESCInferencePipeline

def get_or_create_pond(db: Session, pond_id: str) -> PondModel:
    """Helper to retrieve existing pond or auto-create active default pond."""
    pond = db.query(PondModel).filter(PondModel.pond_id == pond_id).first()
    if not pond:
        pond = PondModel(
            pond_id=pond_id,
            name=f"Pond {pond_id}",
            location="Main Sector",
            status="active"
        )
        db.add(pond)
        db.commit()
        db.refresh(pond)
    return pond

# ============================================================
# POND SERVICES
# ============================================================
def get_all_ponds(db: Session, skip: int = 0, limit: int = 100) -> List[PondModel]:
    return db.query(PondModel).offset(skip).limit(limit).all()

def get_pond_by_id(db: Session, pond_id: str) -> Optional[PondModel]:
    return db.query(PondModel).filter(PondModel.pond_id == pond_id).first()

def create_pond(db: Session, pond_in: PondCreate) -> PondModel:
    existing = get_pond_by_id(db, pond_in.pond_id)
    if existing:
        raise ValueError(f"Pond with pond_id '{pond_in.pond_id}' already exists.")
    
    pond = PondModel(
        pond_id=pond_in.pond_id,
        name=pond_in.name,
        location=pond_in.location or "Main Sector",
        status=pond_in.status or "active"
    )
    db.add(pond)
    db.commit()
    db.refresh(pond)
    return pond

def update_pond(db: Session, pond_id: str, pond_in: PondUpdate) -> Optional[PondModel]:
    pond = get_pond_by_id(db, pond_id)
    if not pond:
        return None
    if pond_in.name is not None:
        pond.name = pond_in.name
    if pond_in.location is not None:
        pond.location = pond_in.location
    if pond_in.status is not None:
        pond.status = pond_in.status
    db.commit()
    db.refresh(pond)
    return pond

def delete_pond(db: Session, pond_id: str) -> bool:
    pond = get_pond_by_id(db, pond_id)
    if not pond:
        return False
    db.delete(pond)
    db.commit()
    return True

# ============================================================
# OBSERVATION SERVICES
# ============================================================
def create_observation(db: Session, obs_in: ObservationCreate) -> ObservationModel:
    get_or_create_pond(db, obs_in.pond_id)
    
    obs = ObservationModel(
        pond_id=obs_in.pond_id,
        date=obs_in.date,
        temperature_c=obs_in.temperature_c,
        dissolved_oxygen_mg_l=obs_in.dissolved_oxygen_mg_l,
        ph=obs_in.ph,
        ammonia_mg_l=obs_in.ammonia_mg_l,
        transparency_cm=obs_in.transparency_cm,
        feeding_score=obs_in.feeding_score,
        abnormal_behavior=obs_in.abnormal_behavior
    )
    db.add(obs)
    db.commit()
    db.refresh(obs)
    return obs

def bulk_create_observations(db: Session, bulk_in: ObservationBulkCreate) -> List[ObservationModel]:
    get_or_create_pond(db, bulk_in.pond_id)
    created_list = []
    for r in bulk_in.readings:
        obs = ObservationModel(
            pond_id=bulk_in.pond_id,
            date=r.date,
            temperature_c=r.temperature_c,
            dissolved_oxygen_mg_l=r.dissolved_oxygen_mg_l,
            ph=r.ph,
            ammonia_mg_l=r.ammonia_mg_l,
            transparency_cm=r.transparency_cm,
            feeding_score=r.feeding_score,
            abnormal_behavior=r.abnormal_behavior
        )
        db.add(obs)
        created_list.append(obs)
    db.commit()
    for o in created_list:
        db.refresh(o)
    return created_list

def get_observations(
    db: Session,
    pond_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 500,
    order: str = "asc"
) -> List[ObservationModel]:
    query = db.query(ObservationModel)
    if pond_id:
        query = query.filter(ObservationModel.pond_id == pond_id)
    if date_from:
        query = query.filter(ObservationModel.date >= date_from)
    if date_to:
        query = query.filter(ObservationModel.date <= date_to)
    if order == "desc":
        query = query.order_by(ObservationModel.date.desc(), ObservationModel.id.desc())
    else:
        query = query.order_by(ObservationModel.date.asc(), ObservationModel.id.asc())
    return query.limit(limit).all()

# ============================================================
# PREDICTION & ML INTEGRATION SERVICES
# ============================================================
def execute_and_store_prediction(
    db: Session,
    pipeline: ESCInferencePipeline,
    payload: dict
) -> PredictionModel:
    """
    Executes ML inference on payload, persists PredictionModel,
    and generates an AlertModel if an outbreak warning is triggered.
    """
    # 1. Run ML inference
    result = pipeline.predict(payload)
    
    pond_id = result["pond_id"]
    get_or_create_pond(db, pond_id)

    readings = payload.get("readings", [])
    prediction_date = readings[-1]["date"] if readings else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    obs_dates = json.dumps([r["date"] for r in readings])

    # 2. Persist Prediction Record
    model_version = pipeline.config.get("version", "2.0.0-transparency")
    pred_record = PredictionModel(
        pond_id=pond_id,
        prediction_date=prediction_date,
        outbreak_probability=result["outbreak_probability"],
        outbreak_prediction=result["outbreak_prediction"],
        threshold=result["threshold"],
        model_version=model_version,
        observation_dates=obs_dates
    )
    db.add(pred_record)
    db.commit()
    db.refresh(pred_record)

    # 3. Alert Generation (Isolated from ML core logic)
    if result["outbreak_prediction"] == 1:
        alert_msg = (
            f"ESC Outbreak Warning for {pond_id}! "
            f"Forecasted Outbreak Probability: {result['outbreak_probability']*100:.1f}% "
            f"(Threshold: {result['threshold']:.2f}). Immediate water quality management recommended."
        )
        alert_record = AlertModel(
            pond_id=pond_id,
            prediction_id=pred_record.id,
            alert_type="outbreak_warning",
            severity="high",
            message=alert_msg,
            is_read=False
        )
        db.add(alert_record)
        db.commit()

    return pred_record

def predict_from_db_observations(
    db: Session,
    pipeline: ESCInferencePipeline,
    pond_id: str
) -> PredictionModel:
    """
    Retrieves the latest 7 chronological observations for pond_id from DB
    and executes ML outbreak forecasting.
    """
    observations = (
        db.query(ObservationModel)
        .filter(ObservationModel.pond_id == pond_id)
        .order_by(ObservationModel.date.desc(), ObservationModel.id.desc())
        .limit(7)
        .all()
    )

    if len(observations) < 7:
        raise ValueError(
            f"Pond '{pond_id}' has {len(observations)} recorded observation(s). "
            f"Exactly 7 daily observations are required for PyTorch OutbreakLSTM sequence inference."
        )

    # Order strictly ascending by date
    observations = sorted(observations, key=lambda x: x.date)

    readings = []
    for obs in observations:
        readings.append({
            "date": obs.date,
            "temperature_c": float(obs.temperature_c),
            "dissolved_oxygen_mg_l": float(obs.dissolved_oxygen_mg_l),
            "ph": float(obs.ph),
            "ammonia_mg_l": float(obs.ammonia_mg_l),
            "transparency_cm": float(obs.transparency_cm),
            "feeding_score": float(obs.feeding_score),
            "abnormal_behavior": int(obs.abnormal_behavior)
        })

    payload = {"pond_id": pond_id, "readings": readings}
    return execute_and_store_prediction(db, pipeline, payload)

def get_predictions(
    db: Session,
    pond_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    outbreak_prediction: Optional[int] = None,
    limit: int = 100
) -> List[PredictionModel]:
    query = db.query(PredictionModel)
    if pond_id:
        query = query.filter(PredictionModel.pond_id == pond_id)
    if date_from:
        query = query.filter(PredictionModel.prediction_date >= date_from)
    if date_to:
        query = query.filter(PredictionModel.prediction_date <= date_to)
    if outbreak_prediction is not None:
        query = query.filter(PredictionModel.outbreak_prediction == outbreak_prediction)
    return query.order_by(PredictionModel.id.desc()).limit(limit).all()

def get_latest_prediction(db: Session, pond_id: str) -> Optional[PredictionModel]:
    return (
        db.query(PredictionModel)
        .filter(PredictionModel.pond_id == pond_id)
        .order_by(PredictionModel.id.desc())
        .first()
    )

def get_prediction_by_id(db: Session, prediction_id: int) -> Optional[PredictionModel]:
    return db.query(PredictionModel).filter(PredictionModel.id == prediction_id).first()

# ============================================================
# ALERT SERVICES
# ============================================================
def get_alerts(
    db: Session,
    pond_id: Optional[str] = None,
    is_read: Optional[bool] = None,
    severity: Optional[str] = None,
    limit: int = 50
) -> List[AlertModel]:
    query = db.query(AlertModel)
    if pond_id:
        query = query.filter(AlertModel.pond_id == pond_id)
    if is_read is not None:
        query = query.filter(AlertModel.is_read == is_read)
    if severity:
        query = query.filter(AlertModel.severity == severity)
    return query.order_by(AlertModel.id.desc()).limit(limit).all()

def mark_alert_read(db: Session, alert_id: int) -> Optional[AlertModel]:
    alert = db.query(AlertModel).filter(AlertModel.id == alert_id).first()
    if alert:
        alert.is_read = True
        db.commit()
        db.refresh(alert)
    return alert

# ============================================================
# DASHBOARD SERVICES
# ============================================================
def get_dashboard_summary_data(db: Session) -> dict:
    total_ponds = db.query(func.count(PondModel.id)).scalar() or 0
    active_ponds = db.query(func.count(PondModel.id)).filter(PondModel.status == "active").scalar() or 0
    
    ponds_with_predictions = db.query(func.count(func.distinct(PredictionModel.pond_id))).scalar() or 0
    total_predictions = db.query(func.count(PredictionModel.id)).scalar() or 0
    unread_alerts_count = db.query(func.count(AlertModel.id)).filter(AlertModel.is_read == False).scalar() or 0

    # Count ponds whose LATEST prediction is an outbreak warning (outbreak_prediction == 1)
    # Use a subquery to find the latest prediction ID per pond (PostgreSQL compatible)
    subq = (
        db.query(func.max(PredictionModel.id).label("max_id"))
        .group_by(PredictionModel.pond_id)
        .subquery()
    )
    
    outbreak_warning_ponds = (
        db.query(func.count(PredictionModel.id))
        .filter(
            PredictionModel.id == subq.c.max_id,
            PredictionModel.outbreak_prediction == 1
        )
        .scalar() or 0
    )

    latest_alerts = get_alerts(db, limit=5)

    return {
        "total_ponds": total_ponds,
        "active_ponds": active_ponds,
        "ponds_with_predictions": ponds_with_predictions,
        "outbreak_warning_ponds": outbreak_warning_ponds,
        "total_predictions": total_predictions,
        "unread_alerts_count": unread_alerts_count,
        "latest_alerts": latest_alerts
    }
