import os
from pathlib import Path

# Paths Setup
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Data Generation Constants
NUM_CARDHOLDERS = 200
NUM_MERCHANTS = 50
HISTORICAL_DAYS = 90
FRAUD_PROBABILITY = 0.006  # ~0.6% baseline fraud rate

# File Paths
RAW_DATA_PATH = DATA_DIR / "transactions.csv"
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# High-Risk Categories
HIGH_RISK_CATEGORIES = ["luxury", "electronics", "online_transfer"]

# Financial Cost Weights for Cost-Sensitive Optimization
# - A False Positive (blocking a legitimate txn) costs the bank a flat remediation/support fee (e.g. $5)
# - A False Negative (missing fraud) costs the bank the FULL transaction amount
COST_FALSE_POSITIVE = 5.0  # USD

# Categories & Spending Ranges (Min, Max, Probability of purchase)
MERCHANT_CATEGORIES = {
    "grocery": {"min": 10.0, "max": 250.0, "weight": 0.35},
    "gas": {"min": 15.0, "max": 75.0, "weight": 0.20},
    "food": {"min": 5.0, "max": 150.0, "weight": 0.25},
    "travel": {"min": 100.0, "max": 2500.0, "weight": 0.05},
    "entertainment": {"min": 10.0, "max": 300.0, "weight": 0.10},
    "electronics": {"min": 50.0, "max": 1800.0, "weight": 0.03},
    "online_transfer": {"min": 20.0, "max": 5000.0, "weight": 0.02}
}
