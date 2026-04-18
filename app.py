# Part 2: Model Serving with FastAPI

## Task 2.1: API Design & Implementation
from pyexpat import features

import pandas as pd
import numpy as np
import uuid

from pydantic import BaseModel, Field
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import joblib
import time
import os

# Global model variable
ml_model = None
start_time = None

def load_models():
    """Explicit function to load models - can be called manually"""
    global ml_model, start_time
    
    print("Loading models...")
    print("Current directory:", os.getcwd())
    print("Models exist:", os.path.exists("models"))
    
    model_path = "models/tuned_random_forest.pkl"
    
    if os.path.exists(model_path):
        ml_model = joblib.load(model_path)
        print("Model loaded")
    else:
        print(f"Model not found at {model_path}")
        
        
    start_time = time.time()

# Load models immediately when module is imported (for tests)
load_models()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs on startup and shutdown."""
    global ml_model, start_time
    
    # Reload if needed
    if ml_model is None:
        load_models()
    
    yield
    print("Shutting down...")
    
app = FastAPI(title ="Taxi Tip Prediction", version = "0.1.0", lifespan=lifespan)

@app.get("/")
def root():
    return {"message": "API is running"}

class TripInput(BaseModel):
    """Input features for taxi trip tip prediction"""
    
    VendorID: int = Field(1, ge=1, le=2, description="Vendor ID")
    PULocationID: int = Field(..., ge=1, le=265, description="Pickup location ID (1-265)")
    DOLocationID: int = Field(..., ge=1, le=265, description="Dropoff location ID (1-265)")
    pickup_hour: int = Field(..., ge=0, le=23, description="Hour of pickup (0-23)")
    pickup_day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    is_weekend: bool = Field(..., description="Whether trip occurred on weekend")

    passenger_count: int = Field(1, ge=1, le=9, description="Number of passengers")
    trip_distance: float = Field(..., gt=0, le=100, description="Trip distance in miles")
    RatecodeID: int = Field(1, ge=1, le=6, description="Rate code (1=Standard, 2=JFK, 3=Newark, 4=Nassau/Westchester, 5=Negotiated, 6=Group ride)")
    
    fare_amount: float = Field(..., gt=0, le=500, description="Fare amount in dollars")
    extra: float = Field(0, ge=0, le=10, description="Extra charges")
    mta_tax: float = Field(0, ge=0, le=5, description="MTA tax")
    tolls_amount: float = Field(0, ge=0, le=100, description="Tolls amount")
    improvement_surcharge: float = Field(0, ge=0, le=5, description="Improvement surcharge")
    congestion_surcharge: float = Field(0, ge=0, le=20, description="Congestion surcharge")
    Airport_fee: float = Field(0, ge=0, le=10, description="Airport fee")
    
    trip_duration_minutes: float = Field(..., gt=0, le=500, description="Trip duration in minutes")
    trip_speed_mph: float = Field(..., ge=0, le=100, description="Average speed in mph")
    log_trip_distance: float = Field(..., description="Natural log of trip distance")
    fare_per_mile: float = Field(..., gt=0, le=50, description="Fare amount per mile")
    fare_per_minute: float = Field(..., gt=0, le=10, description="Fare amount per minute")

    # Example value shown in Swagger UI docs
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }

class PredictionResponse(BaseModel):
    """Response format for single prediction"""
    prediction: float = Field(..., description="Predicted tip amount in dollars")
    prediction_id: str = Field(..., description="Unique identifier for this prediction")
    model_version: str = Field(..., description="Version of model used")

@app.post("/predict", response_model=PredictionResponse)
def predict_tip(trip: TripInput):

    expected_columns = [
        'VendorID', 'passenger_count', 'trip_distance', 'RatecodeID',
        'PULocationID', 'DOLocationID', 'fare_amount', 'extra', 'mta_tax',
        'tolls_amount', 'improvement_surcharge', 'congestion_surcharge',
        'Airport_fee', 'pickup_hour', 'pickup_day_of_week', 'is_weekend',
        'trip_duration_minutes', 'trip_speed_mph', 'log_trip_distance',
        'fare_per_mile', 'fare_per_minute'
    ]

    # expected_columns = [
    #     'passenger_count', 'trip_distance', 'RatecodeID', 'fare_amount',
    #     'extra', 'mta_tax', 'tolls_amount', 'improvement_surcharge',
    #     'congestion_surcharge', 'Airport_fee', 'trip_duration_minutes',
    #     'trip_speed_mph', 'log_trip_distance', 'fare_per_mile', 'fare_per_minute'
    # ]

    input_df = pd.DataFrame([[
        trip.VendorID,
        trip.PULocationID,
        trip.DOLocationID,
        trip.pickup_hour,
        trip.pickup_day_of_week,
        1 if trip.is_weekend else 0,  # Convert bool to int

        trip.passenger_count,
        trip.trip_distance,
        trip.RatecodeID,
        trip.fare_amount,
        trip.extra,
        trip.mta_tax,
        trip.tolls_amount,
        trip.improvement_surcharge,
        trip.congestion_surcharge,
        trip.Airport_fee,
        trip.trip_duration_minutes,
        trip.trip_speed_mph,
        trip.log_trip_distance,
        trip.fare_per_mile,
        trip.fare_per_minute
    ]], columns=expected_columns)

    # Preprocess features
    # features_preprocessed = preprocessor.transform(input_df)

    # Make prediction
    pred = ml_model.predict(input_df)[0]

    return PredictionResponse(
        prediction=pred,
        prediction_id=str(uuid.uuid4()),
        model_version="1.0.0"
    )

## Task 2.2: Enhanced API Features

# Batch Prediction (POST /predict/batch): Accepts a list of trip records (up to 100) and returns predictions for all of them in a single response.
from typing import List

class BatchInput(BaseModel):
    """Input for batch predictions"""
    trips: List[TripInput] = Field(...,max_length=100, description="List of trip records for batch prediction")

class BatchResponse(BaseModel):
    """Response format for batch predictions"""
    predictions: List[PredictionResponse]
    count: int
    processing_time_ms: float

@app.post("/predict/batch", response_model=BatchResponse)
def batch_predict(batch: BatchInput):
    start = time.time()

    expected_columns = [
        'VendorID', 'passenger_count', 'trip_distance', 'RatecodeID',
        'PULocationID', 'DOLocationID', 'fare_amount', 'extra', 'mta_tax',
        'tolls_amount', 'improvement_surcharge', 'congestion_surcharge',
        'Airport_fee', 'pickup_hour', 'pickup_day_of_week', 'is_weekend',
        'trip_duration_minutes', 'trip_speed_mph', 'log_trip_distance',
        'fare_per_mile', 'fare_per_minute'
    ]

    # expected_columns = [
    #     'passenger_count', 'trip_distance', 'RatecodeID', 'fare_amount',
    #     'extra', 'mta_tax', 'tolls_amount', 'improvement_surcharge',
    #     'congestion_surcharge', 'Airport_fee', 'trip_duration_minutes',
    #     'trip_speed_mph', 'log_trip_distance', 'fare_per_mile', 'fare_per_minute'
    # ]

    predictions = []
    for trip in batch.trips:
        input_df = pd.DataFrame([[
            trip.VendorID,
            trip.PULocationID,
            trip.DOLocationID,
            trip.pickup_hour,
            trip.pickup_day_of_week,
            1 if trip.is_weekend else 0,  # Convert bool to int

            trip.passenger_count,
            trip.trip_distance,
            trip.RatecodeID,
            trip.fare_amount,
            trip.extra,
            trip.mta_tax,
            trip.tolls_amount,
            trip.improvement_surcharge,
            trip.congestion_surcharge,
            trip.Airport_fee,
            trip.trip_duration_minutes,
            trip.trip_speed_mph,
            trip.log_trip_distance,
            trip.fare_per_mile,
            trip.fare_per_minute
        ]], columns=expected_columns)

        # features_preprocessed = preprocessor.transform(input_df)
        pred = ml_model.predict(input_df)[0]
        predictions.append(PredictionResponse(
            prediction=round(float(pred), 2),
            prediction_id=str(uuid.uuid4()),
            model_version="1.0.0"
        ))

    elapsed = (time.time() - start) * 1000

    return BatchResponse(
        predictions=predictions,
        count=len(predictions),
        processing_time_ms = round(elapsed, 2)
    )

# Health Check (GET /health): Returns the API status, model loaded status, and model version.

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": ml_model is not None,
        "model_version": "1.0.0",
        "uptime_seconds": round(time.time() - start_time, 1),
    }

# Model Info (GET /model/info): Returns metadata about the currently loaded model: model name, version, feature names, and training metrics (MAE, RMSE, R²).

@app.get("/model/info")
def model_info():
    return {
        "model_name": "Taxi Tip Random Forest Regressor",
        "model_version": "1.0.0",
        "feature_names": [
            "VendorID", "passenger_count", "trip_distance", "RatecodeID", 
            "PULocationID", "DOLocationID", "fare_amount", "extra", 
            "mta_tax", "tolls_amount", "improvement_surcharge", 
            "congestion_surcharge", "Airport_fee", "pickup_hour", 
            "pickup_day_of_week", "is_weekend", "trip_duration_minutes", 
            "trip_speed_mph", "log_trip_distance", "fare_per_mile", 
            "fare_per_minute"
        ],

        # "feature_names": [
        #     "passenger_count", "trip_distance", "RatecodeID", 
        #     "fare_amount", "extra", 
        #     "mta_tax", "tolls_amount", "improvement_surcharge", 
        #     "congestion_surcharge", "Airport_fee", "pickup_hour", 
        #     "trip_speed_mph", "log_trip_distance", "fare_per_mile", 
        #     "fare_per_minute"
        # ],

        "training_metrics": {
            "MAE": 1.19,
            "RMSE": 2.34,
            "R2": 0.68
        }
    }

# Error Handling: Implement a global exception handler that catches unexpected errors and returns a structured JSON error response (HTTP 500) without exposing internal details.
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected error occurred",
            "details": "An unexpected error occurred. Please try again."
        }
    )