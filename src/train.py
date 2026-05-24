import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
import xgboost as xgb
import joblib

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    RAW_DATA_PATH, MODEL_PATH, METRICS_PATH,
    COST_FALSE_POSITIVE
)
from src.generator import generate_dataset
from src.features import FeaturePipeline

def train_model_pipeline():
    # 1. Load or Generate Dataset
    if not RAW_DATA_PATH.exists():
        print(f"Dataset not found at {RAW_DATA_PATH}. Triggering synthetic generation...")
        df, cardholders, merchants = generate_dataset()
    else:
        print(f"Loading existing raw dataset from {RAW_DATA_PATH}...")
        df = pd.read_csv(RAW_DATA_PATH)
        
    print(f"Loaded {len(df)} transactions with {df['is_fraud'].sum()} fraud cases.")
    
    # 2. Extract Features
    print("Extracting features and engineering behavioral profiles...")
    pipeline = FeaturePipeline()
    X, y = pipeline.fit_transform_batch(df)
    
    # Save a lookup of historical cardholder spending averages to bootstrap the streaming service
    # This prevents the cold-start problem when running real-time inference
    # We group by cc_num and take the final value of the expanding aggregate (which represents the overall historical average)
    df_sorted = df.sort_values('timestamp')
    cc_avg_spending = df_sorted.groupby('cc_num')['amt'].mean().to_dict()
    cc_history_list = df_sorted.groupby('cc_num')[['timestamp', 'amt']].apply(
        lambda x: x.tail(10).to_dict('records')
    ).to_dict()
    # Format timestamps as datetime objects for history
    for cc in cc_history_list:
        for txn in cc_history_list[cc]:
            txn['timestamp'] = pd.to_datetime(txn['timestamp'])
            
    # Keep track of cardholder demographic details for profile injection
    cc_demographics = df_sorted.drop_duplicates('cc_num', keep='last')[
        ['cc_num', 'home_lat', 'home_lon', 'cardholder_dob', 'first_name', 'last_name', 'gender', 'job']
    ].set_index('cc_num').to_dict('index')
            
    # 3. Train-Test Split (Chronological split to reflect actual real-time rollouts)
    # 80% train, 20% test
    split_idx = int(len(X) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    print(f"Training class balance: {y_train.sum()} fraud / {len(y_train) - y_train.sum()} legit")
    print(f"Testing class balance: {y_test.sum()} fraud / {len(y_test) - y_test.sum()} legit")
    
    # 4. Handle Imbalance: Calculate XGBoost scale_pos_weight
    ratio = (len(y_train) - sum(y_train)) / sum(y_train)
    print(f"Severe class imbalance detected. Configuring XGBoost scale_pos_weight = {ratio:.2f}")
    
    # 5. Build Pipeline: StandardScaler + XGBoost
    # StandardScaler ensures numerical features are standard-scaled (beneficial for pipeline robustness)
    clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=ratio,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False
    )
    
    model_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', clf)
    ])
    
    # 6. Fit Model
    print("Fitting model...")
    model_pipeline.fit(X_train, y_train)
    
    # 7. Evaluate
    y_probs = model_pipeline.predict_proba(X_test)[:, 1]
    
    # Standard metrics
    roc_auc = roc_auc_score(y_test, y_probs)
    
    precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
    pr_auc = auc(recall, precision)
    
    print(f"Test Set ROC-AUC: {roc_auc:.4f}")
    print(f"Test Set PR-AUC (Gold Standard): {pr_auc:.4f}")
    
    # 8. Business Cost-Benefit Optimization
    # We sweep thresholds from 0.0 to 1.0 to find the decision boundary that minimizes financial loss.
    # We assume:
    # - A False Positive (wrong block) costs flat COST_FALSE_POSITIVE ($5) in sms and support overhead.
    # - A False Negative (missed fraud) costs the full transaction amount (we extract this from the raw test df)
    test_amts = X_test['amt'].values
    
    best_threshold = 0.5
    min_cost = float('inf')
    threshold_sweeps = []
    
    # Sweeping thresholds
    for thresh in np.linspace(0.01, 0.99, 99):
        preds = (y_probs >= thresh).astype(int)
        
        # Calculate costs
        fps = ((preds == 1) & (y_test == 0)).sum()
        fns_indices = ((preds == 0) & (y_test == 1))
        fns_cost = test_amts[fns_indices].sum()
        
        total_cost = (fps * COST_FALSE_POSITIVE) + fns_cost
        
        threshold_sweeps.append({
            "threshold": float(thresh),
            "cost": float(total_cost),
            "false_positives": int(fps),
            "false_negatives": int(fns_indices.sum())
        })
        
        if total_cost < min_cost:
            min_cost = total_cost
            best_threshold = thresh
            
    # Baseline Cost (No Model: Allow all transactions)
    # Under this baseline, we miss ALL fraud (FN = Total Fraud in test set)
    baseline_cost = test_amts[y_test == 1].sum()
    savings = baseline_cost - min_cost
    savings_pct = (savings / baseline_cost) * 100 if baseline_cost > 0 else 0
    
    # Default 0.5 Threshold Cost
    default_preds = (y_probs >= 0.5).astype(int)
    default_fps = ((default_preds == 1) & (y_test == 0)).sum()
    default_fns_cost = test_amts[(default_preds == 0) & (y_test == 1)].sum()
    default_cost = (default_fps * COST_FALSE_POSITIVE) + default_fns_cost
    
    print("\n" + "="*50)
    print("FINANCIAL COST-BENEFIT REPORT")
    print("="*50)
    print(f"Baseline Cost (Allow All):   ${baseline_cost:,.2f}")
    print(f"Default ML Model (Thresh=0.5): ${default_cost:,.2f}")
    print(f"Cost-Optimized Model:        ${min_cost:,.2f}  (Thresh={best_threshold:.3f})")
    print(f"NET SAVINGS VS BASELINE:     ${savings:,.2f} ({savings_pct:.1f}% reduction in loss)")
    print(f"SAVINGS VS DEFAULT ML:       ${default_cost - min_cost:,.2f} additional saved")
    print("="*50 + "\n")
    
    # Standard Classification report at best threshold
    y_preds_opt = (y_probs >= best_threshold).astype(int)
    print("Classification Report at Optimized Threshold:")
    print(classification_report(y_test, y_preds_opt))
    
    # Extract Feature Importance
    raw_xgb_model = model_pipeline.named_steps['model']
    importances = raw_xgb_model.feature_importances_
    feature_importance = {col: float(imp) for col, imp in zip(X_train.columns, importances)}
    # Sort feature importance
    feature_importance = dict(sorted(feature_importance.items(), key=lambda item: item[1], reverse=True))
    
    # 9. Serialize Model & Meta-parameters
    print(f"Saving fully serialized model artifact to {MODEL_PATH}...")
    model_artifact = {
        "pipeline": model_pipeline,
        "optimal_threshold": float(best_threshold),
        "features": list(X_train.columns),
        "cc_averages": cc_avg_spending,
        "cc_history": cc_history_list,
        "cc_demographics": cc_demographics,
    }
    joblib.dump(model_artifact, MODEL_PATH)
    
    # 10. Save Metrics JSON for Dashboard
    metrics = {
        "dataset_size": len(df),
        "fraud_rate": float(df['is_fraud'].mean()),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "optimal_threshold": float(best_threshold),
        "financial_metrics": {
            "baseline_loss": float(baseline_cost),
            "model_loss": float(min_cost),
            "net_savings": float(savings),
            "savings_percentage": float(savings_pct)
        },
        "feature_importance": feature_importance,
        "threshold_sweeps": threshold_sweeps
    }
    
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved cleanly to {METRICS_PATH}")
    
    print("Training pipeline executed successfully!")

if __name__ == "__main__":
    train_model_pipeline()
