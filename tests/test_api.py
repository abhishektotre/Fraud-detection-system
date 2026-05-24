import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.api import app, init_app_state
from src.config import MODEL_PATH

client = TestClient(app)

def test_health_endpoint():
    # Make request
    response = client.get("/api/health")
    assert response.status_code == 200
    res_data = response.json()
    assert "status" in res_data
    assert "model_loaded" in res_data

def test_metrics_endpoint():
    # Verify behavior when metrics do or don't exist
    response = client.get("/api/metrics")
    if MODEL_PATH.exists():
        assert response.status_code == 200
        metrics = response.json()
        assert "dataset_size" in metrics
        assert "pr_auc" in metrics
        assert "feature_importance" in metrics
    else:
        assert response.status_code == 404

def test_predict_endpoint_contract():
    # If the model doesn't exist, we can't run predictions, so we skip or test mock contract
    # We will pass a standard payload
    payload = {
        "cc_num": "4916843058208840",
        "timestamp": "2026-05-24 14:00:00",
        "amt": 50.00,
        "category": "grocery",
        "home_lat": 40.7128,
        "home_lon": -74.0060,
        "merch_lat": 40.7128,
        "merch_lon": -74.0060,
        "cardholder_dob": "1988-06-15"
    }
    
    if MODEL_PATH.exists():
        # Make sure app state is hydrated
        init_app_state()
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200
        res_data = response.json()
        assert "is_fraud" in res_data
        assert "fraud_probability" in res_data
        assert "risk_score" in res_data
        assert "explanations" in res_data
    else:
        # Should raise 503 since model is missing
        response = client.post("/api/predict", json=payload)
        assert response.status_code in [503, 200]  # depending on automatic cold-start trigger
