from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Any, Generic, TypeVar
from datetime import datetime

T = TypeVar("T")

# Standardized API Response Envelopes
class APIResponse(BaseModel, Generic[T]):
    data: Optional[T] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    inference_engine: str
    model_version: str
    threshold: float

# ============================================================
# POND SCHEMAS
# ============================================================
class PondCreate(BaseModel):
    pond_id: str = Field(..., description="Unique pond identifier e.g. Pond_A03", json_schema_extra={"example": "Pond_A03"})
    name: str = Field(..., description="Human readable pond name e.g. North Alpha Pond", json_schema_extra={"example": "North Alpha Pond"})
    location: Optional[str] = Field(default="Sector A", description="Physical pond location", json_schema_extra={"example": "Sector A"})
    status: Optional[str] = Field(default="active", description="Status: 'active' or 'inactive'", json_schema_extra={"example": "active"})

class PondUpdate(BaseModel):
    name: Optional[str] = None
    location: Optional[str] = None
    status: Optional[str] = None

class PondResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pond_id: str
    name: str
    location: Optional[str] = None
    status: str
    created_at: datetime
    updated_at: datetime

# ============================================================
# OBSERVATION SCHEMAS
# ============================================================
class DailyReading(BaseModel):
    date: str = Field(..., description="Date of reading in YYYY-MM-DD format", json_schema_extra={"example": "2026-08-01"})
    temperature_c: float = Field(..., description="Water temperature in degrees Celsius", json_schema_extra={"example": 29.4})
    dissolved_oxygen_mg_l: float = Field(..., description="Dissolved oxygen in mg/L", json_schema_extra={"example": 4.6})
    ph: float = Field(..., description="pH level of pond water", json_schema_extra={"example": 6.9})
    ammonia_mg_l: float = Field(..., description="Ammonia level in mg/L", json_schema_extra={"example": 0.05})
    transparency_cm: float = Field(..., description="Water transparency in cm", json_schema_extra={"example": 27.5})
    feeding_score: float = Field(..., description="Feeding score (0.0 to 1.0)", json_schema_extra={"example": 0.98})
    abnormal_behavior: int = Field(..., description="Abnormal behavior score (0 or 1)", json_schema_extra={"example": 0})

class ObservationCreate(DailyReading):
    pond_id: str = Field(..., description="Pond identifier e.g. Pond_A03", json_schema_extra={"example": "Pond_A03"})

class ObservationBulkCreate(BaseModel):
    pond_id: str = Field(..., description="Pond identifier", json_schema_extra={"example": "Pond_A03"})
    readings: List[DailyReading] = Field(..., description="List of daily readings to persist")

class ObservationResponse(DailyReading):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pond_id: str
    created_at: datetime

# ============================================================
# PREDICTION SCHEMAS
# ============================================================
class PredictRequest(BaseModel):
    pond_id: str = Field(..., description="Unique Identifier of the catfish pond", json_schema_extra={"example": "Pond_A03"})
    readings: List[DailyReading] = Field(..., description="Exactly 7 daily readings in chronological order")

class PredictPondRequest(BaseModel):
    pond_id: str = Field(..., description="Pond identifier to run prediction on using stored observations", json_schema_extra={"example": "Pond_A03"})
    readings: Optional[List[DailyReading]] = Field(default=None, description="Optional explicit 7-day readings payload")

class PredictResponse(BaseModel):
    pond_id: str
    outbreak_probability: float
    outbreak_prediction: int
    threshold: float

class PredictionRecordResponse(PredictResponse):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_date: str
    model_version: str
    observation_dates: Optional[str] = None
    created_at: datetime

# ============================================================
# ALERT SCHEMAS
# ============================================================
class AlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pond_id: str
    prediction_id: int
    alert_type: str
    severity: str
    message: str
    is_read: bool
    created_at: datetime

class AlertUpdate(BaseModel):
    is_read: bool

# ============================================================
# DASHBOARD SCHEMAS
# ============================================================
class DashboardSummaryResponse(BaseModel):
    total_ponds: int
    active_ponds: int
    ponds_with_predictions: int
    outbreak_warning_ponds: int
    total_predictions: int
    unread_alerts_count: int
    latest_alerts: List[AlertResponse]

class MonitoringSeriesPoint(BaseModel):
    date: str
    temperature_c: float
    dissolved_oxygen_mg_l: float
    ph: float
    ammonia_mg_l: float
    transparency_cm: float
    feeding_score: float
    abnormal_behavior: int

class MonitoringSeriesResponse(BaseModel):
    pond_id: str
    series: List[MonitoringSeriesPoint]

class ForecastSeriesPoint(BaseModel):
    prediction_id: int
    pond_id: str
    prediction_date: str
    outbreak_probability: float
    outbreak_prediction: int
    threshold: float
    model_version: str

class ForecastSeriesResponse(BaseModel):
    pond_id: Optional[str] = None
    forecasts: List[ForecastSeriesPoint]
