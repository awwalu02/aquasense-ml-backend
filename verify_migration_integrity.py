#!/usr/bin/env python3
"""
verify_migration_integrity.py
------------------------------
Final automated verification script asserting all 11 integrity requirements.
"""

import os
import json
import joblib
import torch
import pandas as pd
from ml_inference import ESCInferencePipeline

def run_integrity_checks():
    print("==========================================")
    print("RUNNING ARTIFACT & INFERENCE INTEGRITY CHECKS")
    print("==========================================")

    # 1. Model file loads successfully
    model_path = "Model/lstm_outbreak_model.pt"
    assert os.path.exists(model_path), "Model file missing"
    ckpt = torch.load(model_path, map_location="cpu")
    print("✔ 1. PyTorch model file loaded successfully.")

    # 2. Scaler loads successfully
    scaler_path = "Model/scaler.pkl"
    assert os.path.exists(scaler_path), "Scaler file missing"
    scaler = joblib.load(scaler_path)
    print("✔ 2. Scaler file loaded successfully.")

    # 3. Config loads successfully
    config_path = "Model/model_config.json"
    assert os.path.exists(config_path), "Config file missing"
    with open(config_path, "r") as f:
        config = json.load(f)
    print("✔ 3. Configuration JSON loaded successfully.")

    # 4. Config feature order contains exactly 7 features
    feature_order = config.get("feature_order", [])
    assert len(feature_order) == 7, f"Expected 7 features, got {len(feature_order)}"
    print("✔ 4. Config feature order contains exactly 7 features.")

    # 5. Feature index 4 is transparency_cm
    assert feature_order[4] == "transparency_cm", f"Expected index 4 to be transparency_cm, got {feature_order[4]}"
    print("✔ 5. Feature index 4 is 'transparency_cm'.")

    # 6. turbidity_ntu is absent from feature_order
    assert "turbidity_ntu" not in feature_order, "turbidity_ntu is still present in feature_order!"
    print("✔ 6. 'turbidity_ntu' is completely absent from feature_order.")

    # 7. Scaler expects 7 features
    assert len(scaler.mean_) == 7, f"Scaler expects {len(scaler.mean_)} features, expected 7"
    print("✔ 7. Scaler expects exactly 7 features.")

    # 8. LSTM input dimension is 7
    assert ckpt.get("input_dim") == 7, f"LSTM input_dim is {ckpt.get('input_dim')}, expected 7"
    print("✔ 8. PyTorch LSTM input dimension is 7.")

    # 9. Inference accepts transparency_cm
    pipeline = ESCInferencePipeline(model_path=model_path, scaler_path=scaler_path, config_path=config_path)
    assert pipeline.REQUIRED_FEATURES[4] == "transparency_cm"
    print("✔ 9. Inference engine accepts 'transparency_cm'.")

    # 10. Valid 7-day prediction succeeds
    df = pd.read_csv("Model/balanced_synthetic_african_catfish_ESC_dataset_transparency.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    daily_df = (
        df.groupby(["pond_id", "date"])
        .agg({
            "temperature_c": "mean",
            "dissolved_oxygen_mg_l": "mean",
            "ph": "mean",
            "ammonia_mg_l": "mean",
            "transparency_cm": "mean",
            "feeding_score": "mean",
            "abnormal_behavior": "max"
        })
        .reset_index()
        .sort_values(["pond_id", "date"])
    )

    sample_records = daily_df[daily_df["pond_id"] == "Pond_01"].head(7)
    readings = []
    for _, r in sample_records.iterrows():
        readings.append({
            "date": r["date"].strftime("%Y-%m-%d"),
            "temperature_c": float(r["temperature_c"]),
            "dissolved_oxygen_mg_l": float(r["dissolved_oxygen_mg_l"]),
            "ph": float(r["ph"]),
            "ammonia_mg_l": float(r["ammonia_mg_l"]),
            "transparency_cm": float(r["transparency_cm"]),
            "feeding_score": float(r["feeding_score"]),
            "abnormal_behavior": int(r["abnormal_behavior"])
        })

    payload = {"pond_id": "Pond_01", "readings": readings}
    res = pipeline.predict(payload)
    print("✔ 10. Valid 7-day prediction succeeded.")

    # 11. Returned threshold matches model_config.json
    expected_threshold = config.get("provisional_threshold", 0.50)
    assert res["threshold"] == expected_threshold, f"Returned threshold {res['threshold']} != config threshold {expected_threshold}"
    print(f"✔ 11. Returned threshold ({res['threshold']}) matches model_config.json.")

    print("\n==========================================")
    print("ALL 11 ARTIFACT & INFERENCE INTEGRITY CHECKS PASSED!")
    print("==========================================")

if __name__ == "__main__":
    run_integrity_checks()
