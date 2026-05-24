import numpy as np
import pandas as pd
from datetime import datetime
from src.config import HIGH_RISK_CATEGORIES, MERCHANT_CATEGORIES

class FeaturePipeline:
    def __init__(self):
        # High-risk categories set
        self.high_risk_set = set(HIGH_RISK_CATEGORIES)
        
    def calculate_distance(self, lat1, lon1, lat2, lon2):
        """Vectorized Haversine distance in km."""
        R = 6371.0
        
        lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
        lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        return R * c

    def fit_transform_batch(self, df):
        """
        Process a complete pandas DataFrame (batch offline).
        Implements expanding windows and shifting to prevent lookahead bias.
        """
        # Ensure timestamp is datetime
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['cardholder_dob'] = pd.to_datetime(df['cardholder_dob'])
        
        # Sort chronologically to maintain causality
        df = df.sort_values(by='timestamp').reset_index(drop=True)
        
        # 1. Spatial Feature
        df['distance_km'] = self.calculate_distance(
            df['home_lat'], df['home_lon'],
            df['merch_lat'], df['merch_lon']
        )
        
        # 2. Temporal Features
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        
        # Age at transaction time
        df['cardholder_age'] = df['timestamp'].dt.year - df['cardholder_dob'].dt.year
        
        # 3. Category Features
        df['is_high_risk_category'] = df['category'].apply(lambda x: 1 if x in self.high_risk_set else 0)
        
        # 4. Behavioral Profiling (avoiding lookahead bias!)
        # Sort by customer and timestamp for group rolling calculations
        df = df.sort_values(by=['cc_num', 'timestamp']).reset_index(drop=True)
        
        # Cumulative average transaction amount prior to the current transaction (shifted by 1)
        df['cust_prev_avg_amt'] = df.groupby('cc_num')['amt'].transform(
            lambda x: x.shift(1).expanding().mean()
        )
        # Fallback to the current transaction amount if it is the first transaction
        df['cust_prev_avg_amt'] = df['cust_prev_avg_amt'].fillna(df['amt'])
        
        # Ratio of current amount to historical average
        df['amt_to_avg_ratio'] = df['amt'] / df['cust_prev_avg_amt']
        
        # Time since last transaction
        df['prev_timestamp'] = df.groupby('cc_num')['timestamp'].shift(1)
        df['time_since_last_txn'] = (df['timestamp'] - df['prev_timestamp']).dt.total_seconds() / 60.0
        # Fallback to 1440 minutes (1 day) for the first transaction
        df['time_since_last_txn'] = df['time_since_last_txn'].fillna(1440.0)
        
        # Rolling transaction count in last 1 hour and 24 hours
        # In pandas, rolling with timedelta requires index to be DatetimeIndex
        df_index = df.set_index('timestamp')
        
        # Calculate rolling count in last 1 hour
        df['txn_count_1h'] = df_index.groupby('cc_num')['transaction_id'].rolling('1H').count().values
        # Calculate rolling count in last 24 hours
        df['txn_count_24h'] = df_index.groupby('cc_num')['transaction_id'].rolling('24H').count().values
        
        # Drop temporary columns
        df = df.drop(columns=['prev_timestamp'])
        
        # Features to keep for training
        feature_cols = [
            'amt', 'distance_km', 'hour_of_day', 'day_of_week', 'is_weekend', 
            'cardholder_age', 'is_high_risk_category', 'cust_prev_avg_amt', 
            'amt_to_avg_ratio', 'time_since_last_txn', 'txn_count_1h', 'txn_count_24h'
        ]
        
        # Return features and label
        return df[feature_cols].copy(), df['is_fraud'].copy()


class OnlineFeatureTracker:
    """
    Maintains in-memory customer histories to feed the feature pipeline in real-time.
    Eliminates training-serving skew by calculating features identically to the batch model.
    """
    def __init__(self):
        # cc_num -> list of {'timestamp': datetime, 'amt': float}
        self.customer_history = {}
        # cc_num -> {'total_amt': float, 'count': int}
        self.customer_aggregates = {}
        
    def register_transaction(self, tx):
        """Update in-memory state with a new transaction."""
        cc_num = tx["cc_num"]
        ts = pd.to_datetime(tx["timestamp"])
        amt = float(tx["amt"])
        
        # 1. Update rolling window history (keep last 50 transactions to optimize memory)
        if cc_num not in self.customer_history:
            self.customer_history[cc_num] = []
        self.customer_history[cc_num].append({"timestamp": ts, "amt": amt})
        if len(self.customer_history[cc_num]) > 50:
            self.customer_history[cc_num].pop(0)
            
        # 2. Update expanding window aggregates
        if cc_num not in self.customer_aggregates:
            self.customer_aggregates[cc_num] = {"total_amt": 0.0, "count": 0}
        self.customer_aggregates[cc_num]["total_amt"] += amt
        self.customer_aggregates[cc_num]["count"] += 1

    def extract_features(self, tx):
        """
        Extract features for a SINGLE incoming transaction based on historical state.
        This runs BEFORE registering the transaction to prevent lookahead bias!
        """
        cc_num = tx["cc_num"]
        ts = pd.to_datetime(tx["timestamp"])
        amt = float(tx["amt"])
        dob = pd.to_datetime(tx["cardholder_dob"])
        
        # 1. Spatial Feature
        distance_km = FeaturePipeline().calculate_distance(
            float(tx["home_lat"]), float(tx["home_lon"]),
            float(tx["merch_lat"]), float(tx["merch_lon"])
        )
        
        # 2. Temporal Features
        hour_of_day = ts.hour
        day_of_week = ts.dayofweek
        is_weekend = 1 if day_of_week >= 5 else 0
        cardholder_age = ts.year - dob.year
        
        # 3. Category Features
        is_high_risk_category = 1 if tx["category"] in HIGH_RISK_CATEGORIES else 0
        
        # 4. Behavioral Profiling (expanding & rolling)
        history = self.customer_history.get(cc_num, [])
        aggregates = self.customer_aggregates.get(cc_num, None)
        
        # Historical average amount prior to current transaction
        if aggregates and aggregates["count"] > 0:
            cust_prev_avg_amt = aggregates["total_amt"] / aggregates["count"]
        else:
            cust_prev_avg_amt = amt
            
        amt_to_avg_ratio = amt / cust_prev_avg_amt
        
        # Time since last transaction
        if history:
            last_tx_time = history[-1]["timestamp"]
            time_since_last_txn = (ts - last_tx_time).total_seconds() / 60.0
        else:
            time_since_last_txn = 1440.0  # 1 day default
            
        # Rolling transactions in last 1H and 24H
        txn_count_1h = 1
        txn_count_24h = 1
        
        for h_tx in history:
            h_ts = h_tx["timestamp"]
            time_diff_min = (ts - h_ts).total_seconds() / 60.0
            if 0 <= time_diff_min <= 60.0:
                txn_count_1h += 1
            if 0 <= time_diff_min <= 1440.0:
                txn_count_24h += 1
                
        # Return features mapped exactly to XGBoost column order
        return {
            "amt": amt,
            "distance_km": distance_km,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "cardholder_age": cardholder_age,
            "is_high_risk_category": is_high_risk_category,
            "cust_prev_avg_amt": cust_prev_avg_amt,
            "amt_to_avg_ratio": amt_to_avg_ratio,
            "time_since_last_txn": time_since_last_txn,
            "txn_count_1h": txn_count_1h,
            "txn_count_24h": txn_count_24h
        }
