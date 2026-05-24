import pytest
import numpy as np
import pandas as pd
from datetime import datetime
from src.features import FeaturePipeline, OnlineFeatureTracker

def test_haversine_distance():
    pipeline = FeaturePipeline()
    # Coordinates for NY and SF
    lat1, lon1 = 40.7128, -74.0060
    lat2, lon2 = 37.7749, -122.4194
    
    dist = pipeline.calculate_distance(lat1, lon1, lat2, lon2)
    # Distance NY -> SF is roughly 4129 km
    assert dist > 4000
    assert dist < 4300
    
    # Same point distance should be 0
    assert pipeline.calculate_distance(lat1, lon1, lat1, lon1) == 0.0

def test_fit_transform_batch():
    pipeline = FeaturePipeline()
    
    mock_data = pd.DataFrame([{
        "transaction_id": "tx_1",
        "cc_num": "12345678",
        "timestamp": "2026-05-24 10:00:00",
        "amt": 50.0,
        "merchant_id": "m_1",
        "merchant_name": "Grocery_1",
        "category": "grocery",
        "merch_lat": 40.7128,
        "merch_lon": -74.0060,
        "home_lat": 40.7128,
        "home_lon": -74.0060,
        "cardholder_dob": "1990-01-01",
        "is_fraud": 0,
        "fraud_pattern": 0
    }])
    
    X, y = pipeline.fit_transform_batch(mock_data)
    
    assert len(X) == 1
    assert "distance_km" in X.columns
    assert X.iloc[0]["distance_km"] == 0.0
    assert X.iloc[0]["hour_of_day"] == 10
    assert X.iloc[0]["cardholder_age"] == 36 # 2026 - 1990
    assert X.iloc[0]["is_high_risk_category"] == 0

def test_online_feature_tracker():
    tracker = OnlineFeatureTracker()
    
    tx1 = {
        "cc_num": "4111",
        "timestamp": "2026-05-24 10:00:00",
        "amt": 100.00,
        "category": "grocery",
        "home_lat": 40.7128,
        "home_lon": -74.0060,
        "merch_lat": 40.7128,
        "merch_lon": -74.0060,
        "cardholder_dob": "1990-01-01"
    }
    
    # 1. First transaction features (cold start lookup)
    f1 = tracker.extract_features(tx1)
    assert f1["amt"] == 100.00
    assert f1["distance_km"] == 0.0
    assert f1["txn_count_1h"] == 1
    assert f1["cust_prev_avg_amt"] == 100.00  # Fallback to current transaction
    
    # Register transaction
    tracker.register_transaction(tx1)
    
    # 2. Second transaction features (rolling aggregate evaluation)
    tx2 = {
        "cc_num": "4111",
        "timestamp": "2026-05-24 10:15:00", # 15 mins later
        "amt": 200.00,
        "category": "electronics",
        "home_lat": 40.7128,
        "home_lon": -74.0060,
        "merch_lat": 40.8128, # slightly different location
        "merch_lon": -74.0060,
        "cardholder_dob": "1990-01-01"
    }
    
    f2 = tracker.extract_features(tx2)
    assert f2["amt"] == 200.00
    assert f2["cust_prev_avg_amt"] == 100.00  # Shifted expanding mean
    assert f2["amt_to_avg_ratio"] == 2.0      # 200 / 100
    assert f2["time_since_last_txn"] == 15.0  # 15 minutes diff
    assert f2["txn_count_1h"] == 2           # 2 transactions within 1 hour
