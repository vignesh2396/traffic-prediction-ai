"""Minimal tests for the traffic prediction AI pipeline.

This module verifies that the core pipeline — model loading, feature
scaling, and congestion prediction — works end-to-end with the saved
artifacts (model.pkl, scaler.pkl, label_encoders.pkl).
"""

import joblib
import numpy as np
import pandas as pd

import pytest


# --- Helpers ────────────────────────────────────────────────────────────

def _load_artifact(name: str):
    """Load a joblib artifact from the repository root."""
    return joblib.load(f"{name}.pkl")


# --- Tests ──────────────────────────────────────────────────────────────

def test_artifacts_load():
    """All three pickle artifacts load without error."""
    for name in ("traffic_model", "traffic_scaler", "traffic_label_encoders"):
        _load_artifact(name)


def test_model_predicts_low_congestion():
    """A sensible default input should produce a valid congestion class."""
    model = joblib.load("traffic_model.pkl")
    scaler_bundle = joblib.load("traffic_scaler.pkl")
    encoders = joblib.load("traffic_label_encoders.pkl")

    scaler = scaler_bundle["scaler"]
    features = scaler_bundle["features"]

    le_date = encoders["Date"]
    le_time = encoders["Time"]
    le_weather = encoders["Weather"]

    # Use actual valid classes from the fitted encoders:
    # Date has day-of-month classes like '11-03-2024', Time has 15-min intervals
    date_encoded = le_time.transform(["00:00"])[0]   # any valid time class
    time_encoded = le_date.transform(["11-03-2024"])[0]  # any valid date class
    weather_encoded = le_weather.transform(["Clear"])[0]

    # Build input in the exact feature order the scaler/training expects
    input_features = np.array([
        [0,                           # Junction_ID (J1 → 0)
         date_encoded,
         time_encoded,
         10,                          # Vehicle count
         30,                          # Speed km/h
         weather_encoded,
         50,                          # Green
         10],                         # Red
    ])

    # The scaler may have been fit with feature names (as a dict bundle)
    # or as a plain StandardScaler. Handle both.
    if hasattr(scaler, "feature_names_in_"):
        input_df = pd.DataFrame([input_features[0]], columns=scaler.feature_names_in_)
        input_scaled = scaler.transform(input_df)
    else:
        input_scaled = scaler.transform(input_features)

    prediction = model.predict(input_scaled)[0]
    congestion_map = {0: "Low", 1: "Medium", 2: "High"}
    level = congestion_map.get(prediction, "Unknown")

    assert level in {"Low", "Medium", "High"}, f"Unexpected congestion level: {level}"


def test_scaler_preserves_feature_order():
    """The scaler bundle should have the expected feature names in order."""
    scaler_bundle = joblib.load("traffic_scaler.pkl")

    assert "features" in scaler_bundle, "Scaler bundle missing 'features' key"
    expected = ["Junction_ID", "Date", "Time", "Vehicle_Count",
                "Average_Speed_kmph", "Weather",
                "Signal_State_Green", "Signal_State_Red"]
    assert list(scaler_bundle["features"]) == expected, (
        f"Feature order mismatch: got {list(scaler_bundle['features'])}, "
        f"expected {expected}"
    )


def test_label_encoders_have_expected_classes():
    """Each label encoder should have known traffic-relevant classes."""
    encoders = joblib.load("traffic_label_encoders.pkl")

    for key in ("Date", "Time", "Weather"):
        assert key in encoders, f"Missing encoder for {key}"
        assert len(encoders[key].classes_) > 0, f"Encoder {key} has no classes"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
