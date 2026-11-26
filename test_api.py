import os
import json
import pandas as pd
from fastapi.testclient import TestClient

if "DATABASE_URL" not in os.environ:
    os.environ["DATABASE_URL"] = "sqlite:///./test_api_esc.db"

from main import app
from database import engine, Base

client = TestClient(app)


def setup_module(module):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def teardown_module(module):
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    if os.path.exists("test_api_esc.db"):
        try:
            os.remove("test_api_esc.db")
        except Exception:
            pass


def test_ml_inference_api():
    run_api_tests()


def run_api_tests():
    print("==========================================")
    print("STARTING FASTAPI ML INFERENCE API TESTS")
    print("==========================================")

    # 1. Test GET /health
    print("\n--- TEST 1: GET /health ---")
    response = client.get("/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {response.json()}")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["inference_engine"] == "loaded"
    print("✔ TEST 1 PASSED: Health endpoint operating normally.")

    # Prepare valid 7-day readings payload from dataset
    df = pd.read_csv("balanced_synthetic_african_catfish_ESC_dataset_transparency.csv")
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

    # 2. Test POST /predict with 7 valid readings
    print("\n--- TEST 2: POST /predict (7 Valid Readings) ---")
    response = client.post("/predict", json=valid_payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["pond_id"] == sample_pond
    assert 0.0 <= res_data["outbreak_probability"] <= 1.0
    assert res_data["outbreak_prediction"] in [0, 1]
    assert res_data["threshold"] == 0.50
    print("✔ TEST 2 PASSED: Valid prediction endpoint returned correct structure and data.")

    # 3. Test POST /predict with 6 readings (Invalid)
    print("\n--- TEST 3: POST /predict (6 Readings - Invalid) ---")
    invalid_6 = {
        "pond_id": sample_pond,
        "readings": readings[:6]
    }
    response = client.post("/predict", json=invalid_6)
    print(f"Status Code: {response.status_code}")
    print(f"Response Error Detail: {response.json()}")
    assert response.status_code in [400, 422]
    print("✔ TEST 3 PASSED: 6-reading request successfully rejected.")

    # 4. Test POST /predict with missing required feature 'ph'
    print("\n--- TEST 4: POST /predict (Missing 'ph' Feature - Invalid) ---")
    bad_readings = [dict(r) for r in readings]
    del bad_readings[2]["ph"]
    invalid_missing_ph = {
        "pond_id": sample_pond,
        "readings": bad_readings
    }
    response = client.post("/predict", json=invalid_missing_ph)
    print(f"Status Code: {response.status_code}")
    print(f"Response Error Detail: {response.json()}")
    assert response.status_code in [400, 422]
    print("✔ TEST 4 PASSED: Missing feature request successfully rejected.")

    # 5. Test POST /predict with invalid date format
    print("\n--- TEST 5: POST /predict (Invalid Date Format - Invalid) ---")
    bad_date_readings = [dict(r) for r in readings]
    bad_date_readings[0]["date"] = "01-08-2026"  # Wrong format (DD-MM-YYYY)
    invalid_date = {
        "pond_id": sample_pond,
        "readings": bad_date_readings
    }
    response = client.post("/predict", json=invalid_date)
    print(f"Status Code: {response.status_code}")
    print(f"Response Error Detail: {response.json()}")
    assert response.status_code in [400, 422]
    print("✔ TEST 5 PASSED: Invalid date format request successfully rejected.")

    # 6. Test POST /predict with non-numeric feature
    print("\n--- TEST 6: POST /predict (Non-Numeric Feature Value - Invalid) ---")
    bad_numeric_readings = [dict(r) for r in readings]
    bad_numeric_readings[0]["temperature_c"] = "high"
    invalid_numeric = {
        "pond_id": sample_pond,
        "readings": bad_numeric_readings
    }
    response = client.post("/predict", json=invalid_numeric)
    print(f"Status Code: {response.status_code}")
    print(f"Response Error Detail: {response.json()}")
    assert response.status_code in [400, 422]
    print("✔ TEST 6 PASSED: Non-numeric feature value request successfully rejected.")

    print("\n==========================================")
    print("ALL FASTAPI ML INFERENCE API TESTS PASSED!")
    print("==========================================")

if __name__ == "__main__":
    run_api_tests()
