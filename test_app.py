# Part 2: Model Serving with FastAPI

## Task 2.3: API Testing

# test_app.py - COMPLETE VERSION

from fastapi.testclient import TestClient
import os
import sys

# Add current directory to path if needed
assert os.path.exists("models/tuned_random_forest.pkl"), "Model file not found!"

# Import the app
from app import app

# Create test client
client = TestClient(app)


def test_root():
    """Test root endpoint"""
    response = client.get("/")
    print(f"Root response status: {response.status_code}")
    assert response.status_code == 200
    assert "message" in response.json()

def test_health():
    """Test health endpoint"""
    response = client.get("/health")
    print(f"Health response status: {response.status_code}")
    print(f"Health response body: {response.text}")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True

def test_model_info():
    """Test model info returns metadata"""
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "model_version" in data
    assert "feature_names" in data
    assert isinstance(data["feature_names"], list)
    assert len(data["feature_names"]) > 0

def test_predict():
    """Test predict endpoint"""
    valid_input = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,

        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    response = client.post("/predict", json=valid_input)
    print(f"Predict response status: {response.status_code}")
    print(f"Predict response body: {response.text[:200] if response.text else 'empty'}")
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "prediction_id" in data


def test_batch_prediction_valid():
    """Test successful batch prediction with multiple records"""
    record = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    batch_input = {"trips": [record] * 3}
    response = client.post("/predict/batch", json=batch_input)
    
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3
    assert "processing_time_ms" in data
    assert isinstance(data["processing_time_ms"], (int, float))
    
    # Check each prediction
    for pred in data["predictions"]:
        assert "prediction" in pred
        assert "prediction_id" in pred
        assert "model_version" in pred

def test_batch_max_records():
    """Test batch prediction with exactly 100 records (max allowed)"""
    record = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    batch_input = {"trips": [record] * 100}
    response = client.post("/predict/batch", json=batch_input)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 100

def test_predict_missing_field():
    """Test that missing required field returns 422 validation error"""
    invalid_input = {
        "VendorID": 1,
        "passenger_count": 1,
        "trip_distance": 5.1
        # Missing many required fields like fare_amount, pickup_hour, etc.
    }
    
    response = client.post("/predict", json=invalid_input)
    assert response.status_code == 422  # Validation error


def test_predict_wrong_type():
    """Test that wrong data type returns 422 validation error"""
    invalid_input = {
        "VendorID": "not_a_number",  # String instead of int
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    response = client.post("/predict", json=invalid_input)
    assert response.status_code == 422


def test_predict_out_of_range():
    """Test that out-of-range values return 422 validation error"""
    invalid_input = {
        "VendorID": 99,  # VendorID must be 1 or 2 (out of range)
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 25,  # Hour must be 0-23 (out of range)
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    response = client.post("/predict", json=invalid_input)
    assert response.status_code == 422


def test_edge_case_small_distance():
    """Test edge case: very small but positive trip distance"""
    edge_input = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 0.1,  # Very small but positive
        "RatecodeID": 1,
        "fare_amount": 2.50,
        "extra": 0,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 0.3,
        "congestion_surcharge": 0,
        "Airport_fee": 0,
        "trip_duration_minutes": 2.0,
        "trip_speed_mph": 3.0,
        "log_trip_distance": -2.302,
        "fare_per_mile": 25.0,
        "fare_per_minute": 1.25
    }
    
    response = client.post("/predict", json=edge_input)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] >= 0  # Tip should be non-negative


def test_edge_case_extreme_fare():
    """Test edge case: very high fare amount"""
    edge_input = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 50.0,
        "RatecodeID": 1,
        "fare_amount": 450.0,  # Very high but within limit (max 500)
        "extra": 10.0,
        "mta_tax": 0.5,
        "tolls_amount": 50.0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 20.0,
        "Airport_fee": 10.0,
        "trip_duration_minutes": 120.0,
        "trip_speed_mph": 25.0,
        "log_trip_distance": 3.912,
        "fare_per_mile": 9.0,
        "fare_per_minute": 3.75
    }
    
    response = client.post("/predict", json=edge_input)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))


def test_edge_case_default_values():
    """Test that default values work correctly"""
    edge_input = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        # passenger_count omitted - should default to 1
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        # extra omitted - should default to 0
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    response = client.post("/predict", json=edge_input)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "prediction_id" in data


def test_batch_min_records():
    """Test batch prediction with 1 record (minimum)"""
    record = {
        "VendorID": 1,
        "PULocationID": 236,
        "DOLocationID": 79,
        "pickup_hour": 14,
        "pickup_day_of_week": 2,
        "is_weekend": False,
        "passenger_count": 1,
        "trip_distance": 5.1,
        "RatecodeID": 1,
        "fare_amount": 15.50,
        "extra": 3.5,
        "mta_tax": 0.5,
        "tolls_amount": 0,
        "improvement_surcharge": 1.0,
        "congestion_surcharge": 2.5,
        "Airport_fee": 0,
        "trip_duration_minutes": 15.5,
        "trip_speed_mph": 19.74,
        "log_trip_distance": 1.629,
        "fare_per_mile": 3.04,
        "fare_per_minute": 1.0
    }
    
    batch_input = {"trips": [record]}
    response = client.post("/predict/batch", json=batch_input)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 1
    assert len(data["predictions"]) == 1