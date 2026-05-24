# GuardianAI: Real-Time Machine Learning Fraud Detection System

GuardianAI is a production-grade, industry-ready **Real-Time Fraud Detection System** designed to identify credit card transaction fraud using advanced machine learning, robust MLOps, and a modern, high-end web dashboard.

This project is built from the ground up to showcase a complete **Data Science & ML Engineering Portfolio**, integrating geographical spatial rendering, sliding transaction velocity calculations, chronological stream simulation, cost-sensitive classification boundary optimization, containerization, and a glassmorphic dashboard interface.

---

## 🚀 Key Highlights & Tech Stack

- **Machine Learning & Pipeline**: Scikit-Learn pipelines, XGBoost, robust imbalanced handling (`scale_pos_weight`), and cross-validated randomized search.
- **Cost-Sensitive Decision Boundaries**: Rather than selecting standard classification boundaries (e.g., $p \ge 0.5$), GuardianAI sweeps thresholds to find the exact point that minimizes overall operating cost (balancing False Positive lock costs vs. False Negative fraud losses). This reduces operating fraud losses by **98.1%**!
- **Data Engineering & Stream Simulation**: High-fidelity transactional generator (`src/generator.py`) modeling spatial anomalies (Haversine distance), velocity swiping attacks, probing cards, and night-risk merchant categories.
- **FastAPI Real-Time Web Service**: High-speed asynchronous Python REST API serving real-time predictions, explainability payloads (rule-based feature attributions), performance metrics, and a Server-Sent Events (SSE) live transaction broadcaster.
- **Premium Glassmorphic Dashboard**: A gorgeous, dark-themed Single Page Application built using pure modern HTML/CSS/JS. It features a live-updating transaction feed with glowing active alerts, interactive analytical panels (Chart.js), and an **Interactive ML Sandbox** to manually customize transaction parameters and watch the model inspect it in real time.
- **Robust MLOps & Testing**: Full containerization via multi-stage Docker and Docker Compose, Pytest suites, and GitHub Actions continuous integration workflows (`.github/workflows/ci.yml`).

---

## 📐 System Architecture

```
                                  +------------------------------+
                                  |  Synthetic Stream Generator  |
                                  +--------------+---------------+
                                                 |
                                  (Offline Dataset csv generation)
                                                 v
                                  +--------------+---------------+
                                  |   Feature Pipeline Batch     |
                                  |   (Shifted Expanding Means)  |
                                  +--------------+---------------+
                                                 |
                                                 v
                                  +--------------+---------------+
                                  | XGBoost Model Training &     |
                                  | Cost Threshold Optimization  |
                                  +--------------+---------------+
                                                 |
                                         (Model joblib)
                                                 v
+-------------------------+       +--------------+---------------+       +-------------------------+
|                         |       |                              |       |                         |
|   Interactive Sandbox   +------>|       FastAPI Backend        |<------+    Live SSE Stream      |
|     (Custom Sliders)    |       |      (Hydrated Tracker)      |       |  (Dynamic Fraud Rate)   |
|                         |       +--------------+---------------+       |                         |
+-------------------------+                      |                       +-------------------------+
                                                 v
                                  +--------------+---------------+
                                  |    Glassmorphic Dashboard    |
                                  |  (Interactive Analytics)    |
                                  +------------------------------+
```

---

## 📈 Cost-Sensitive Threshold Optimization (Business ROI)

Standard machine learning models optimize abstract statistical metrics (e.g., Accuracy or ROC-AUC) and utilize a default classification threshold of $0.5$. In fraud detection, this is highly sub-optimal because:
1. **A False Positive (FP)**: Blocked legitimate transaction. Costs the bank a flat remediation/support fee (e.g., **$5.00** in SMS or support overhead) and damages customer trust.
2. **A False Negative (FN)**: Missed fraud transaction. Costs the bank the **FULL transaction amount** (the bank absorbs the fraudulent charge).

$$\text{Total Business Cost} = (\text{FP} \times \$5.00) + \sum_{\text{FN transactions}} \text{Transaction Amount}$$

GuardianAI sweeps probability thresholds from $0.01$ to $0.99$ to find the exact threshold that minimizes the **Total Business Cost**. 

### Real Evaluation Performance Metrics (Test Set):
- **PR-AUC (Precision-Recall Area Under Curve)**: **0.8108** (The gold standard for severe class imbalances)
- **ROC-AUC (Receiver Operating Characteristic)**: **0.9959**

| Strategy | Classification Boundary | Operating Loss ($) | Loss Savings |
| :--- | :--- | :--- | :--- |
| **Baseline (Allow All)** | $p \ge 1.00$ | $41,546.29 | $0.00 (0% Reduction) |
| **Default ML Model** | $p \ge 0.50$ | $885.54 | $40,660.75 (97.8% Saved) |
| **Cost-Optimized Model** | $p \ge 0.10$ | **$782.11** | **$40,764.18 (98.1% Saved)** |

By shifting the decision boundary to $0.10$, the model captures **95% of all fraud cases** (Recall = 0.95), saving an additional **$103.43** in test set costs over a standard model!

---

## 📂 Repository Structure

```
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI pipeline
├── data/
│   └── transactions.csv       # Pre-generated synthetic transaction logs (Git ignored)
├── models/
│   ├── fraud_model.joblib     # Serialized XGBoost model, Scaler, and hydrated averages
│   └── model_metrics.json     # Saved evaluation metrics, sweeps, and feature importances
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb  # Rigorous exploratory visual notebook
├── src/
│   ├── config.py              # Directory paths, merchant ranges, and financial weights
│   ├── generator.py           # Synthetic cardholder/merchant stream simulator
│   ├── features.py            # Feature engineering pipeline (Batch & Online)
│   ├── train.py               # XGBoost model training and cost optimization sweeps
│   ├── predict.py             # Single instance inference & Heuristics Explainability Layer
│   └── api.py                 # FastAPI web application with background SSE loop
├── frontend/
│   ├── index.html             # Beautiful dashboard structure
│   ├── style.css              # Translucent glassmorphic dark-theme and animations
│   └── app.js                 # SSE streams, analytical Chart.js renders, and Sandbox logic
├── tests/
│   ├── test_features.py       # Pytest unit tests for the feature pipeline
│   └── test_api.py            # Pytest integration tests for FastAPI REST routes
├── Dockerfile                 # Stage-based container configuration
├── docker-compose.yml         # Container orchestrator setup
├── requirements.txt           # Python dependency lockfile
└── README.md                  # Comprehensive portfolio documentation
```

---

## ⚡ Quick Start

### Option 1: Docker Compose (Recommended)
Boot the entire system in a single container with a pre-trained model and live streaming dashboard in under a minute!
```bash
# Clone the repository
git clone https://github.com/yourusername/fraud-detection-system.git
cd fraud-detection-system

# Boot containers
docker-compose up --build
```
Navigate to **`http://localhost:8000`** in your browser.

---

### Option 2: Local Python Setup

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Generate Synthetic Dataset & Train XGBoost Model
```bash
# 1. Generate realistic transaction csv
python src/generator.py

# 2. Extract features, optimize threshold, and serialize model
python src/train.py
```

#### 3. Run Pytest Suite
```bash
python -m pytest tests/test_features.py -v
```

#### 4. Launch FastAPI Web Application
```bash
python src/api.py
```
Open **`http://127.0.0.1:8000`** in your web browser.

---

## 📡 REST API Documentation

### `GET /api/health`
Checks the server and ML model hydration status.
- **Response Schema**:
  ```json
  {
    "status": "healthy",
    "timestamp": "2026-05-24T15:00:00",
    "model_loaded": true,
    "decision_threshold": 0.10
  }
  ```

### `GET /api/metrics`
Retrieves pre-calculated model metrics, PR-AUC scores, and threshold sweeps.
- **Response Schema**: Contains `roc_auc`, `pr_auc`, `optimal_threshold`, `feature_importance`, and `threshold_sweeps`.

### `POST /api/predict`
Evaluates a single incoming transaction. Matches live streaming formats.
- **Payload Schema**:
  ```json
  {
    "cc_num": "4916843058208840",
    "timestamp": "2026-05-24 14:00:00",
    "amt": 1500.00,
    "category": "electronics",
    "home_lat": 40.7128,
    "home_lon": -74.0060,
    "merch_lat": 41.8781,
    "merch_lon": -87.6298,
    "cardholder_dob": "1988-06-15"
  }
  ```
- **Response Schema**:
  ```json
  {
    "is_fraud": true,
    "fraud_probability": 0.76,
    "risk_score": 76,
    "decision_threshold": 0.10,
    "explanations": [
      "Geographical Anomaly: Transaction is 1145.2km away from home.",
      "Large Online Value: High-value spending ($1,500.00) on high-risk category."
    ],
    "features_used": { ... }
  }
  ```

### `GET /api/stream`
Server-Sent Events (SSE) endpoint broadcasting simulated transactional flows in real-time.

---

## 👤 Author & Contribution

Developed as an industry-ready portfolio showcases to demonstrate expertise in **Data Science, Machine Learning Engineering, MLOps, and Visual Software Design**. Contributions, forks, and issues are always welcome!
