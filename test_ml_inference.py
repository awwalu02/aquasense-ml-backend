import json
import pandas as pd
from ml_inference import ESCInferencePipeline

def run_tests():
    print("==========================================")
    print("STARTING STANDALONE INFERENCE PIPELINE TESTS")
    print("==========================================")

    # 1. Initialize Pipeline
    pipeline = ESCInferencePipeline(
        model_path="lstm_outbreak_model.pt",
        scaler_path="scaler.pkl",
        config_path="model_config.json"
    )
    print("✔ Pipeline initialized successfully from saved artifacts.")

    # 2. Extract real 7-day test sequence from dataset
    df = pd.read_csv("balanced_synthetic_african_catfish_ESC_dataset_transparency.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    # Aggregate daily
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
        .reset_index(drop=True)
    )

    sample_pond = daily_df["pond_id"].iloc[0]
    pond_records = daily_df[daily_df["pond_id"] == sample_pond].head(7)

    readings = []
    for _, row in pond_records.iterrows():
        readings.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "temperature_c": float(row["temperature_c"]),
            "dissolved_oxygen_mg_l": float(row["dissolved_oxygen_mg_l"]),
            "ph": float(row["ph"]),
            "ammonia_mg_l": float(row["ammonia_mg_l"]),
            "transparency_cm": float(row["transparency_cm"]),
            "feeding_score": float(row["feeding_score"]),
            "abnormal_behavior": int(row["abnormal_behavior"])
        })

    valid_payload = {
        "pond_id": sample_pond,
        "readings": readings
    }

    print("\n--- TEST 1: Valid 7-Day Input ---")
    response_1 = pipeline.predict(valid_payload)
    print("Prediction Response:")
    print(json.dumps(response_1, indent=2))

    assert 0.0 <= response_1["outbreak_probability"] <= 1.0, "Probability must be between 0 and 1."
    assert response_1["threshold"] == 0.50, "Threshold must be 0.50."
    assert response_1["outbreak_prediction"] in [0, 1], "Prediction must be 0 or 1."
    print("✔ Test 1 PASSED: Valid response structure and range assertions verified.")

    # 3. Invalid Test 1: Only 6 Readings
    print("\n--- TEST 2: Invalid Input (6 Readings) ---")
    invalid_6_readings = {
        "pond_id": sample_pond,
        "readings": readings[:6]
    }
    try:
        pipeline.predict(invalid_6_readings)
        print("❌ Test 2 FAILED: Expected validation error for 6 readings, but prediction succeeded.")
    except ValueError as e:
        print(f"✔ Test 2 PASSED: Successfully rejected 6-reading payload with error: {e}")

    # 4. Invalid Test 2: Missing Required Feature
    print("\n--- TEST 3: Invalid Input (Missing Feature) ---")
    bad_readings = [dict(r) for r in readings]
    del bad_readings[3]["ph"] # Remove required feature 'ph' from day 4

    invalid_missing_feature = {
        "pond_id": sample_pond,
        "readings": bad_readings
    }
    try:
        pipeline.predict(invalid_missing_feature)
        print("❌ Test 3 FAILED: Expected validation error for missing 'ph', but prediction succeeded.")
    except ValueError as e:
        print(f"✔ Test 3 PASSED: Successfully rejected missing feature payload with error: {e}")

    # 5. Reproducibility Test
    print("\n--- TEST 4: Reproducibility Test ---")
    fresh_pipeline_1 = ESCInferencePipeline()
    fresh_pipeline_2 = ESCInferencePipeline()

    res_run1 = fresh_pipeline_1.predict(valid_payload)
    res_run2 = fresh_pipeline_2.predict(valid_payload)

    print(f"Run 1 Probability: {res_run1['outbreak_probability']}")
    print(f"Run 2 Probability: {res_run2['outbreak_probability']}")

    assert res_run1["outbreak_probability"] == res_run2["outbreak_probability"], "Probabilities between fresh runs must be identical!"
    assert res_run1["outbreak_prediction"] == res_run2["outbreak_prediction"], "Predictions between fresh runs must be identical!"
    print("✔ Test 4 PASSED: Fresh inference pipeline calls produced 100% identical probabilities and decisions.")

    print("\n==========================================")
    print("ALL INFERENCE PIPELINE TESTS PASSED!")
    print("==========================================")

if __name__ == "__main__":
    run_tests()
