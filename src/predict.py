import joblib
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import MODEL_PATH, HIGH_RISK_CATEGORIES

class FraudPredictor:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run training first.")
        
        # Load artifacts
        self.artifact = joblib.load(MODEL_PATH)
        self.pipeline = self.artifact["pipeline"]
        self.threshold = self.artifact["optimal_threshold"]
        self.feature_cols = self.artifact["features"]
        
    def predict_single(self, raw_tx, engineered_features):
        """
        Run inference on engineered features and generate explainability reasons.
        """
        # Convert dictionary to DataFrame with matching columns order
        feat_df = pd.DataFrame([engineered_features])[self.feature_cols]
        
        # Calculate fraud probability
        prob = float(self.pipeline.predict_proba(feat_df)[0, 1])
        risk_score = int(prob * 100)
        
        # Binary prediction using optimized decision threshold
        is_fraud = prob >= self.threshold
        
        # Generate human-readable reasons (Explainability Layer)
        reasons = []
        
        amt = float(engineered_features["amt"])
        distance = float(engineered_features["distance_km"])
        ratio = float(engineered_features["amt_to_avg_ratio"])
        velocity_1h = int(engineered_features["txn_count_1h"])
        time_diff = float(engineered_features["time_since_last_txn"])
        hour = int(engineered_features["hour_of_day"])
        is_high_risk = int(engineered_features["is_high_risk_category"])
        
        # Explainable heuristics aligned with feature thresholds
        if distance > 300:
            reasons.append(f"Geographical Anomaly: Transaction is {distance:.1f}km away from cardholder's home address.")
        if ratio > 4.5:
            reasons.append(f"Spending Spike: Transaction amount (${amt:,.2f}) is {ratio:.1f}x the cardholder's historical average.")
        if velocity_1h >= 3:
            reasons.append(f"High Velocity: {velocity_1h} transactions detected in the last hour (possible card swipe attack).")
        if time_diff < 3.0:
            reasons.append(f"Rapid Succession: Transaction occurred only {time_diff:.1f} minutes after the previous one.")
        if is_high_risk and hour in [1, 2, 3, 4]:
            reasons.append(f"Suspicious Hours: High-risk category purchase made at {hour:02d}:00 AM.")
        if is_high_risk and amt > 1000:
            reasons.append(f"Large Online Value: High-value spending (${amt:,.2f}) on a high-risk digital asset/transfer category.")
            
        # Fallback explanation if model is highly confident but no rule triggered
        if prob > 0.7 and not reasons:
            reasons.append("Model Flag: Pattern matches high-dimensional fraud profile characteristics.")
            
        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": prob,
            "risk_score": risk_score,
            "decision_threshold": self.threshold,
            "explanations": reasons,
            "features_used": engineered_features
        }
