import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    RAW_DATA_PATH, NUM_CARDHOLDERS, NUM_MERCHANTS, HISTORICAL_DAYS,
    FRAUD_PROBABILITY, MERCHANT_CATEGORIES, HIGH_RISK_CATEGORIES
)

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

def generate_cardholders(n=NUM_CARDHOLDERS):
    """Generate mock cardholder profiles centered around major US hubs."""
    hubs = [
        {"name": "New York", "lat": 40.7128, "lon": -74.0060},
        {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194},
        {"name": "Chicago", "lat": 41.8781, "lon": -87.6298},
        {"name": "Miami", "lat": 25.7617, "lon": -80.1918},
        {"name": "Houston", "lat": 29.7604, "lon": -95.3698}
    ]
    
    cardholders = []
    for i in range(n):
        hub = random.choice(hubs)
        # Randomly distribute locations around the city hub within ~50km radius
        lat_offset = np.random.normal(0, 0.25)
        lon_offset = np.random.normal(0, 0.25)
        
        avg_spending = float(np.random.lognormal(mean=3.5, sigma=0.5))  # avg spend around $30 - $60
        avg_spending = max(10.0, min(avg_spending, 300.0))
        
        cardholders.append({
            "cc_num": f"4{random.randint(1000, 9999)}{random.randint(1000, 9999)}{random.randint(1000, 9999)}{random.randint(1000, 9999)}",
            "first_name": random.choice(["John", "Sarah", "Michael", "Emily", "David", "Jessica", "James", "Amanda", "Robert", "Ashley"]),
            "last_name": random.choice(["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez"]),
            "gender": random.choice(["M", "F"]),
            "job": random.choice(["Software Engineer", "Teacher", "Doctor", "Designer", "Manager", "Analyst", "Sales Associate", "Writer"]),
            "dob": (datetime.now() - timedelta(days=random.randint(18*365, 75*365))).strftime("%Y-%m-%d"),
            "home_lat": hub["lat"] + lat_offset,
            "home_lon": hub["lon"] + lon_offset,
            "avg_spending": avg_spending
        })
    return cardholders

def generate_merchants(n=NUM_MERCHANTS):
    """Generate mock merchant locations distributed globally or locally."""
    hubs = [
        {"name": "New York", "lat": 40.7128, "lon": -74.0060},
        {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194},
        {"name": "Chicago", "lat": 41.8781, "lon": -87.6298},
        {"name": "Miami", "lat": 25.7617, "lon": -80.1918},
        {"name": "Houston", "lat": 29.7604, "lon": -95.3698}
    ]
    
    categories = list(MERCHANT_CATEGORIES.keys())
    category_weights = [MERCHANT_CATEGORIES[c]["weight"] for c in categories]
    
    merchants = []
    for i in range(n):
        hub = random.choice(hubs)
        lat_offset = np.random.normal(0, 0.4)
        lon_offset = np.random.normal(0, 0.4)
        
        category = random.choices(categories, weights=category_weights, k=1)[0]
        
        merchants.append({
            "merchant_id": f"merch_{uuid.uuid4().hex[:12]}",
            "merchant_name": f"{category.capitalize()}_{random.randint(100, 999)} Inc.",
            "category": category,
            "merch_lat": hub["lat"] + lat_offset,
            "merch_lon": hub["lon"] + lon_offset
        })
    return merchants

def calculate_haversine(lat1, lon1, lat2, lon2):
    """Vectorized / single instance Haversine distance calculator."""
    # Radius of the Earth in km
    R = 6371.0
    
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    return R * c

def generate_single_transaction(cardholder, merchant, timestamp, is_fraud=False, fraud_pattern=None):
    """Generate a single highly-structured transaction."""
    category = merchant["category"]
    cat_config = MERCHANT_CATEGORIES[category]
    
    # Baseline normal spending model
    if not is_fraud:
        amt = np.random.lognormal(mean=np.log(cardholder["avg_spending"]), sigma=0.4)
        amt = max(cat_config["min"], min(amt, cat_config["max"]))
        # Normal distance is typical of home region
        distance = calculate_haversine(cardholder["home_lat"], cardholder["home_lon"], merchant["merch_lat"], merchant["merch_lon"])
        # If normal transaction, cap distance: sometimes people travel, but keep it mostly close
        if distance > 200 and random.random() > 0.05:
            # force merchant closer for standard transactions
            merchant_lat = cardholder["home_lat"] + np.random.normal(0, 0.1)
            merchant_lon = cardholder["home_lon"] + np.random.normal(0, 0.1)
        else:
            merchant_lat = merchant["merch_lat"]
            merchant_lon = merchant["merch_lon"]
    else:
        # FRAUD PATTERNS
        if not fraud_pattern:
            fraud_pattern = random.choice([1, 2, 3, 4])
            
        if fraud_pattern == 1:
            # Pattern 1: Location Anomaly (Far away physical purchase)
            amt = np.random.uniform(50, 500)
            # Put merchant across the country (~1000km to 5000km away)
            merchant_lat = cardholder["home_lat"] + np.random.uniform(10, 30) * random.choice([-1, 1])
            merchant_lon = cardholder["home_lon"] + np.random.uniform(10, 30) * random.choice([-1, 1])
        elif fraud_pattern == 2:
            # Pattern 2: Velocity spike (Small window, frequent spending)
            amt = np.random.uniform(10, 150)
            merchant_lat = merchant["merch_lat"]
            merchant_lon = merchant["merch_lon"]
        elif fraud_pattern == 3:
            # Pattern 3: High value luxury midnight run
            amt = np.random.uniform(800, 4500)
            merchant_lat = merchant["merch_lat"]
            merchant_lon = merchant["merch_lon"]
            # Force high-risk category
            high_risk_merch = merchant.copy()
            high_risk_merch["category"] = random.choice(HIGH_RISK_CATEGORIES)
            merchant = high_risk_merch
        elif fraud_pattern == 4:
            # Pattern 4: Micro-Probing (Small validation txn)
            amt = 1.00
            merchant_lat = merchant["merch_lat"]
            merchant_lon = merchant["merch_lon"]
            
    # Final distance check
    distance = calculate_haversine(cardholder["home_lat"], cardholder["home_lon"], merchant_lat, merchant_lon)
    
    return {
        "transaction_id": f"tx_{uuid.uuid4().hex[:12]}",
        "cc_num": cardholder["cc_num"],
        "first_name": cardholder["first_name"],
        "last_name": cardholder["last_name"],
        "gender": cardholder["gender"],
        "job": cardholder["job"],
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "amt": round(amt, 2),
        "merchant_id": merchant["merchant_id"],
        "merchant_name": merchant["merchant_name"],
        "category": merchant["category"],
        "merch_lat": merchant_lat,
        "merch_lon": merchant_lon,
        "home_lat": cardholder["home_lat"],
        "home_lon": cardholder["home_lon"],
        "cardholder_dob": cardholder["dob"],
        "is_fraud": 1 if is_fraud else 0,
        "fraud_pattern": fraud_pattern if is_fraud else 0
    }

def generate_dataset(days=HISTORICAL_DAYS):
    """Generate complete historical transaction dataset for ML training."""
    print("Generating synthetic cardholders and merchants...")
    cardholders = generate_cardholders()
    merchants = generate_merchants()
    
    start_time = datetime.now() - timedelta(days=days)
    
    transactions = []
    
    # Generate background clean transactions for each cardholder
    print(f"Simulating {days} days of transactional history...")
    for cardholder in cardholders:
        current_time = start_time
        # Each cardholder makes ~1.5 transactions per day
        total_txs = int(np.random.poisson(lam=1.5 * days))
        
        time_increments = np.random.exponential(scale=(days * 24 * 60) / max(total_txs, 1), size=total_txs)
        time_increments = np.sort(time_increments)
        
        for inc in time_increments:
            current_time = start_time + timedelta(minutes=float(inc))
            if current_time > datetime.now():
                break
                
            # Pick a merchant
            merchant = random.choice(merchants)
            
            # Determine if this transaction will be fraudulent
            is_fraud = random.random() < FRAUD_PROBABILITY
            
            if is_fraud:
                # Random pattern
                pattern = random.choice([1, 2, 3, 4])
                if pattern == 2:
                    # Velocity attack: generate 3 rapid txns in a row
                    for k in range(3):
                        rapid_time = current_time + timedelta(minutes=random.randint(1, 5) * k)
                        txn = generate_single_transaction(cardholder, random.choice(merchants), rapid_time, is_fraud=True, fraud_pattern=2)
                        transactions.append(txn)
                elif pattern == 4:
                    # Probing: $1.00 check followed by massive txn
                    probe_txn = generate_single_transaction(cardholder, merchant, current_time, is_fraud=True, fraud_pattern=4)
                    transactions.append(probe_txn)
                    
                    large_time = current_time + timedelta(minutes=random.randint(1, 3))
                    large_merchant = random.choice([m for m in merchants if m["category"] in HIGH_RISK_CATEGORIES])
                    large_txn = generate_single_transaction(cardholder, large_merchant, large_time, is_fraud=True, fraud_pattern=3)
                    transactions.append(large_txn)
                else:
                    txn = generate_single_transaction(cardholder, merchant, current_time, is_fraud=True, fraud_pattern=pattern)
                    transactions.append(txn)
            else:
                # Standard legit transaction
                txn = generate_single_transaction(cardholder, merchant, current_time, is_fraud=False)
                transactions.append(txn)
                
    df = pd.DataFrame(transactions)
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    
    # Save to disk
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Data generation complete! Saved {len(df)} transactions to {RAW_DATA_PATH}")
    print(f"Total Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean() * 100:.3f}%)")
    return df, cardholders, merchants

if __name__ == "__main__":
    generate_dataset()
