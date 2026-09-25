from datetime import datetime, timezone
from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from database import Base

def utc_now():
    return datetime.now(timezone.utc)

class PondModel(Base):
    __tablename__ = "ponds"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    pond_id = Column(String(50), unique=True, index=True, nullable=False)
    name = Column(String(100), nullable=False)
    location = Column(String(150), nullable=True, default="Sector A")
    status = Column(String(20), nullable=False, default="active")  # 'active' or 'inactive'
    created_at = Column(DateTime(timezone=True), default=utc_now)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

    observations = relationship("ObservationModel", back_populates="pond", cascade="all, delete-orphan")
    predictions = relationship("PredictionModel", back_populates="pond", cascade="all, delete-orphan")
    alerts = relationship("AlertModel", back_populates="pond", cascade="all, delete-orphan")


class ObservationModel(Base):
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    pond_id = Column(String(50), ForeignKey("ponds.pond_id", ondelete="CASCADE"), index=True, nullable=False)
    date = Column(String(10), index=True, nullable=False)  # 'YYYY-MM-DD'
    temperature_c = Column(Float, nullable=False)
    dissolved_oxygen_mg_l = Column(Float, nullable=False)
    ph = Column(Float, nullable=False)
    ammonia_mg_l = Column(Float, nullable=False)
    transparency_cm = Column(Float, nullable=False)
    feeding_score = Column(Float, nullable=False)
    abnormal_behavior = Column(Integer, nullable=False)  # 0 or 1
    created_at = Column(DateTime(timezone=True), default=utc_now)

    pond = relationship("PondModel", back_populates="observations")


class PredictionModel(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    pond_id = Column(String(50), ForeignKey("ponds.pond_id", ondelete="CASCADE"), index=True, nullable=False)
    prediction_date = Column(String(10), index=True, nullable=False)  # 'YYYY-MM-DD'
    outbreak_probability = Column(Float, nullable=False)
    outbreak_prediction = Column(Integer, nullable=False)  # 0 or 1
    threshold = Column(Float, nullable=False)
    model_version = Column(String(50), nullable=False)
    observation_dates = Column(Text, nullable=True)  # JSON or CSV list of dates/IDs for traceability
    created_at = Column(DateTime(timezone=True), default=utc_now)

    pond = relationship("PondModel", back_populates="predictions")
    alerts = relationship("AlertModel", back_populates="prediction", cascade="all, delete-orphan")


class AlertModel(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    pond_id = Column(String(50), ForeignKey("ponds.pond_id", ondelete="CASCADE"), index=True, nullable=False)
    prediction_id = Column(Integer, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False)
    alert_type = Column(String(50), nullable=False, default="outbreak_warning")
    severity = Column(String(20), nullable=False, default="high")  # 'high', 'medium', 'low'
    message = Column(Text, nullable=False)
    is_read = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=utc_now)

    pond = relationship("PondModel", back_populates="alerts")
    prediction = relationship("PredictionModel", back_populates="alerts")
