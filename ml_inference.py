import os
import json
import joblib
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime

# ============================================================
# PyTorch Model Architecture Definition
# ============================================================
class OutbreakLSTM(nn.Module):
    """
    PyTorch LSTM Model for ESC Outbreak Forecasting.
    Expects input shape: (batch_size, sequence_length=7, num_features=7)
    """
    def __init__(self, input_dim=7, hidden_dim=32, num_layers=1, dropout=0.2):
        super(OutbreakLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        out = self.dropout(last_out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out


# ============================================================
# Standalone Inference Pipeline Class
# ============================================================
class ESCInferencePipeline:
    """
    Independent inference engine that encapsulates model loading,
    strict input validation, feature scaling, and outbreak prediction.
    """
    REQUIRED_FEATURES = [
        "temperature_c",
        "dissolved_oxygen_mg_l",
        "ph",
        "ammonia_mg_l",
        "transparency_cm",
        "feeding_score",
        "abnormal_behavior"
    ]
    REQUIRED_SEQUENCE_LENGTH = 7

    def __init__(
        self,
        model_path="lstm_outbreak_model.pt",
        scaler_path="scaler.pkl",
        config_path="model_config.json"
    ):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.config_path = config_path
        
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads and verifies configuration metadata, scaler, and PyTorch model weights."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found at: {self.config_path}")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler file not found at: {self.scaler_path}")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at: {self.model_path}")

        # 1. Load Config
        with open(self.config_path, "r") as f:
            self.config = json.load(f)
        
        self.threshold = float(self.config.get("provisional_threshold", 0.50))
        self.feature_order = self.config.get("feature_order", self.REQUIRED_FEATURES)
        self.sequence_length = int(self.config.get("sequence_length", self.REQUIRED_SEQUENCE_LENGTH))

        # Verify config alignment
        if self.feature_order != self.REQUIRED_FEATURES:
            raise ValueError(f"Config feature order mismatch! Expected {self.REQUIRED_FEATURES}, got {self.feature_order}")
        if self.sequence_length != self.REQUIRED_SEQUENCE_LENGTH:
            raise ValueError(f"Config sequence length mismatch! Expected {self.REQUIRED_SEQUENCE_LENGTH}, got {self.sequence_length}")

        # 2. Load Scaler
        self.scaler = joblib.load(self.scaler_path)

        # 3. Load & Reconstruct PyTorch Model
        checkpoint = torch.load(self.model_path, map_location=torch.device('cpu'))
        input_dim = checkpoint.get("input_dim", 7)
        hidden_dim = checkpoint.get("hidden_dim", 32)
        num_layers = checkpoint.get("num_layers", 1)
        dropout = checkpoint.get("dropout", 0.2)

        self.model = OutbreakLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def validate_input(self, payload: dict) -> dict:
        """
        Validates input structure:
        - Must contain 'readings' array of exactly 7 chronological readings.
        - Every reading must include all required 7 numeric features.
        - Dates must be valid and chronologically ascending.
        """
        if not isinstance(payload, dict):
            raise ValueError("Input payload must be a JSON object / Python dictionary.")

        readings = payload.get("readings")
        if readings is None or not isinstance(readings, list):
            raise ValueError("Input payload must contain a 'readings' list.")

        if len(readings) != self.REQUIRED_SEQUENCE_LENGTH:
            raise ValueError(f"Input payload must contain exactly {self.REQUIRED_SEQUENCE_LENGTH} readings. Got {len(readings)}.")

        parsed_dates = []
        for idx, reading in enumerate(readings):
            if not isinstance(reading, dict):
                raise ValueError(f"Reading at index {idx} is not a valid object.")

            # Date validation
            date_str = reading.get("date")
            if not date_str or not isinstance(date_str, str):
                raise ValueError(f"Reading at index {idx} is missing a valid 'date' string.")
            try:
                d = datetime.strptime(date_str, "%Y-%m-%d")
                parsed_dates.append(d)
            except ValueError:
                raise ValueError(f"Reading at index {idx} has invalid date format '{date_str}'. Expected 'YYYY-MM-DD'.")

            # Feature existence and numeric type check
            for feat in self.REQUIRED_FEATURES:
                if feat not in reading:
                    raise ValueError(f"Reading at index {idx} (date {date_str}) is missing required feature '{feat}'.")
                val = reading[feat]
                if val is None or not isinstance(val, (int, float, np.number)) or isinstance(val, bool):
                    raise ValueError(f"Reading at index {idx} (date {date_str}) feature '{feat}' must be a numeric value. Got {type(val).__name__}: {val}")

        # Chronological order check
        for i in range(1, len(parsed_dates)):
            if parsed_dates[i] <= parsed_dates[i-1]:
                raise ValueError(f"Readings are not in strictly ascending chronological order: {parsed_dates[i-1].strftime('%Y-%m-%d')} >= {parsed_dates[i].strftime('%Y-%m-%d')}.")

        return payload

    def preprocess(self, payload: dict) -> np.ndarray:
        """
        Extracts 7x7 feature matrix, applies StandardScaler transform, and reshapes for model input.
        """
        readings = payload["readings"]
        
        # Build 7x7 matrix following exact feature ordering
        feature_matrix = []
        for reading in readings:
            row = [float(reading[feat]) for feat in self.REQUIRED_FEATURES]
            feature_matrix.append(row)

        feature_matrix = np.array(feature_matrix, dtype=np.float32) # shape: (7, 7)

        # Reshape to 2D for scaler transform, then back to (1, 7, 7)
        feature_matrix_2d = feature_matrix.reshape(-1, len(self.REQUIRED_FEATURES)) # shape: (7, 7)
        scaled_2d = self.scaler.transform(feature_matrix_2d)
        scaled_3d = scaled_2d.reshape(1, self.REQUIRED_SEQUENCE_LENGTH, len(self.REQUIRED_FEATURES))
        
        return scaled_3d

    def predict(self, payload: dict) -> dict:
        """
        Executes end-to-end inference workflow:
        1. Validate input
        2. Preprocess & scale
        3. Model forward pass
        4. Compute sigmoid probability
        5. Apply threshold
        6. Return structured prediction
        """
        validated_payload = self.validate_input(payload)
        scaled_input = self.preprocess(validated_payload)

        # PyTorch Model Forward Pass
        with torch.no_grad():
            tensor_input = torch.tensor(scaled_input, dtype=torch.float32)
            logits = self.model(tensor_input)
            prob = torch.sigmoid(logits).item()

        prob = float(np.round(prob, 4))
        prediction = 1 if prob >= self.threshold else 0

        pond_id = payload.get("pond_id", "Unknown")

        return {
            "pond_id": pond_id,
            "outbreak_probability": prob,
            "outbreak_prediction": prediction,
            "threshold": self.threshold
        }
