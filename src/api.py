import asyncio
import os
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import joblib

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import BASE_DIR, MODEL_PATH, METRICS_PATH, HIGH_RISK_CATEGORIES, MERCHANT_CATEGORIES
from src.features import OnlineFeatureTracker
from src.predict import FraudPredictor
from src.generator import generate_single_transaction

# Initialize FastAPI App
app = FastAPI(
    title="Real-Time Fraud Detection System API",
    description="Production-grade API serving XGBoost fraud classifications with cost-sensitive optimizations.",
    version="1.0.0"
)

# Enable CORS for frontend cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for caching model and tracking state
predictor = None
tracker = None
model_metadata = None

def init_app_state():
    """Bootstraps the model, predictors, and historical state trackers."""
    global predictor, tracker, model_metadata
    
    if not MODEL_PATH.exists():
        print(f"Model file not found at {MODEL_PATH}. App starting in cold-mode.")
        return False
        
    try:
        # Load serialized model pipeline and training states
        predictor = FraudPredictor()
        tracker = OnlineFeatureTracker()
        
        # Load full metadata for simulation bootstrap
        model_metadata = joblib.load(MODEL_PATH)
        
        # Hydrate the real-time tracker with pre-calculated historical data to avoid cold-start problems
        cc_averages = model_metadata.get("cc_averages", {})
        cc_history = model_metadata.get("cc_history", {})
        
        # Inject averages
        for cc_num, avg in cc_averages.items():
            tracker.customer_aggregates[cc_num] = {
                "total_amt": float(avg * 10),  # seed with 10 txns equivalent value
                "count": 10
            }
            
        # Inject recent transaction timestamps
        for cc_num, hist in cc_history.items():
            tracker.customer_history[cc_num] = [
                {"timestamp": pd_ts, "amt": float(txn["amt"])}
                for txn in hist if (pd_ts := txn.get("timestamp")) is not None
            ]
            
        print("Model, predictor, and historical state successfully hydrated!")
        return True
    except Exception as e:
        print(f"Failed to initialize app state: {e}")
        return False

# Trigger state initialization on startup
@app.on_event("startup")
def startup_event():
    init_app_state()

# ----------------- REST API Endpoints -----------------

@app.get("/api/health")
def health_check():
    """Health check endpoint to verify API and model availability."""
    model_loaded = predictor is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model_loaded,
        "decision_threshold": predictor.threshold if model_loaded else None
    }

@app.get("/api/metrics")
def get_metrics():
    """Retrieve model performance and cost-savings statistics."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics not found. Run model training first.")
    
    with open(METRICS_PATH, "r") as f:
        metrics_data = json.load(f)
    return metrics_data

@app.post("/api/predict")
def predict_transaction(tx_payload: dict):
    """
    Scans a single transaction in real-time.
    Payload matches the raw transaction model:
    {
       "cc_num": "4123456789...",
       "timestamp": "2026-05-24 14:00:00",
       "amt": 250.50,
       "merch_lat": 40.71,
       "merch_lon": -74.00,
       "home_lat": 40.73,
       "home_lon": -74.02,
       "cardholder_dob": "1985-06-15",
       "category": "grocery"
    }
    """
    global predictor, tracker
    if not predictor or not tracker:
        # Fallback hydration
        success = init_app_state()
        if not success:
            raise HTTPException(status_code=503, detail="Model and predictors not loaded or trained.")
            
    try:
        # 1. Extract streaming engineered features using tracker history
        # (This runs BEFORE registering the transaction to prevent lookahead leak)
        engineered = tracker.extract_features(tx_payload)
        
        # Support custom slider overrides from the ML Sandbox
        if "custom_override" in tx_payload:
            overrides = tx_payload["custom_override"]
            for k, v in overrides.items():
                if k in engineered:
                    engineered[k] = float(v)
            # Recompute derived ratio feature if average is affected
            if "amt_to_avg_ratio" in overrides:
                engineered["amt_to_avg_ratio"] = float(overrides["amt_to_avg_ratio"])
                engineered["cust_prev_avg_amt"] = tx_payload["amt"] / engineered["amt_to_avg_ratio"]
        
        # 2. Add extra dynamic payload details required for explainability rules
        engineered["category"] = tx_payload["category"]
        
        # 3. Perform inference
        prediction = predictor.predict_single(tx_payload, engineered)
        
        # 4. Register transaction in memory to update rolling averages and frequency counts (skip if sandbox)
        if "custom_override" not in tx_payload:
            tracker.register_transaction(tx_payload)
        
        return prediction
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failure: {str(e)}")

# ----------------- Streaming Transaction Simulator -----------------

async def simulate_transaction_stream():
    """Generates continuous realistic stream of transactions for dashboard consumption."""
    global model_metadata, tracker, predictor
    
    if not model_metadata or not tracker:
        init_app_state()
        if not model_metadata:
            yield "data: {\"error\": \"Model not loaded. Please train model.\"}\n\n"
            return
            
    # List of demographics keys (card numbers)
    cc_list = list(model_metadata["cc_demographics"].keys())
    
    # Mock merchant list
    hubs = [
        {"lat": 40.7128, "lon": -74.0060}, # NY
        {"lat": 37.7749, "lon": -122.4194}, # SF
        {"lat": 41.8781, "lon": -87.6298}, # Chicago
        {"lat": 25.7617, "lon": -80.1918}, # Miami
        {"lat": 29.7604, "lon": -95.3698}  # Houston
    ]
    
    # Generate list of mock merchants
    categories = list(MERCHANT_CATEGORIES.keys())
    merchants = []
    for idx in range(30):
        hub = random.choice(hubs)
        category = random.choice(categories)
        merchants.append({
            "merchant_id": f"merch_stream_{idx}",
            "merchant_name": f"{category.capitalize()}_{random.randint(100, 999)} LLC",
            "category": category,
            "merch_lat": hub["lat"] + random.uniform(-0.3, 0.3),
            "merch_lon": hub["lon"] + random.uniform(-0.3, 0.3)
        })
        
    print("Background simulated stream started...")
    
    # Simulation loop
    while True:
        try:
            # Pick random cardholder
            cc_num = random.choice(cc_list)
            cardholder = model_metadata["cc_demographics"][cc_num]
            cardholder["cc_num"] = cc_num
            cardholder["dob"] = cardholder["cardholder_dob"]
            
            # Select merchant
            merchant = random.choice(merchants)
            
            # Artificially inflate fraud rate in simulated stream to ~12%
            # to make the dashboard visually active and exciting for recruiters
            is_fraud = random.random() < 0.12
            
            # Pick a random fraud pattern if it's fraudulent
            fraud_pattern = random.choice([1, 2, 3, 4]) if is_fraud else None
            
            now_ts = datetime.now()
            
            # If pattern 2 (velocity attack), emit 3 transactions sequentially
            if is_fraud and fraud_pattern == 2:
                for k in range(3):
                    txn_time = now_ts + timedelta(seconds=k * 2)
                    tx = generate_single_transaction(cardholder, merchant, txn_time, is_fraud=True, fraud_pattern=2)
                    
                    # Core pipeline execution
                    engineered = tracker.extract_features(tx)
                    engineered["category"] = tx["category"]
                    prediction = predictor.predict_single(tx, engineered)
                    tracker.register_transaction(tx)
                    
                    # Pack payload
                    sse_payload = {
                        "transaction": tx,
                        "analysis": prediction
                    }
                    
                    yield f"data: {json.dumps(sse_payload)}\n\n"
                    await asyncio.sleep(1.0)
            else:
                tx = generate_single_transaction(cardholder, merchant, now_ts, is_fraud=is_fraud, fraud_pattern=fraud_pattern)
                
                # Core pipeline execution
                engineered = tracker.extract_features(tx)
                engineered["category"] = tx["category"]
                prediction = predictor.predict_single(tx, engineered)
                tracker.register_transaction(tx)
                
                # Pack payload
                sse_payload = {
                    "transaction": tx,
                    "analysis": prediction
                }
                
                yield f"data: {json.dumps(sse_payload)}\n\n"
                
            # Random delay before next event (e.g. 1.5 - 4 seconds)
            await asyncio.sleep(random.uniform(1.5, 4.0))
            
        except Exception as e:
            print(f"Error in simulated stream loop: {e}")
            await asyncio.sleep(2.0)

@app.get("/api/stream")
def get_stream(request: Request):
    """Event stream serving simulated real-time transactions."""
    return StreamingResponse(
        simulate_transaction_stream(),
        media_type="text/event-stream"
    )

# ----------------- Frontend & Static Files -----------------

# Mount frontend directory for static assets
frontend_path = BASE_DIR / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

@app.get("/")
def read_root():
    """Serves the primary beautiful dashboard HTML interface."""
    index_file = frontend_path / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    else:
        return {"message": "Frontend interface not yet implemented. Please create index.html in the frontend folder."}

if __name__ == "__main__":
    # Get port from environment or default to 8000
    port = int(os.environ.get("PORT", 8000))
    print(f"Starting server on http://localhost:{port}")
    uvicorn.run("src.api:app", host="127.0.0.1", port=port, reload=True)
