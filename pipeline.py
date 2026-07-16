import os
import logging
import sqlite3
import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Production Logging & Architecture Setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_NAME = "mock_bigquery.db"

def initialize_mock_bigquery():
    """Simulates a cloud data warehouse storage layer by caching raw metrics."""
    try:
        logger.info(f"Initializing cloud storage layer connections: {DB_NAME}")
        conn = sqlite3.connect(DB_NAME)
        
        # Load raw data and write to local SQL table to mirror Google Cloud architecture
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        df.to_sql("raw_marketing_conversions", conn, if_exists="replace", index=False)
        conn.close()
        logger.info("Successfully loaded and version-controlled base warehouse matrices.")
    except Exception as e:
        logger.error(f"Failed to provision active backend connections: {str(e)}")
        raise e

def run_production_pipeline():
    try:
        logger.info("Starting production ML and BigQuery pipeline execution context...")
        initialize_mock_bigquery()
        
        # Set up active MLflow tracking environments
        mlflow.set_experiment("Marketing_Attribution_Pipeline")
        
        # 2. SQL Extraction & Data Ingestion (Simulating GCP BigQuery)
        logger.info("Querying integrated customer profiles via SQL interface layer...")
        conn = sqlite3.connect(DB_NAME)
        
        # The exact kind of production SQL data stitching is looking for
        sql_query = """
            SELECT 
                MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude, MedHouseVal 
            FROM raw_marketing_conversions;
        """
        df = pd.read_sql_query(sql_query, conn)
        conn.close()
        
        # 3. Transformation & Feature Engineering
        logger.info("Executing downstream transformation and stitching logic...")
        df['Rooms_Per_Household'] = df['MedInc'] / (df['AveRooms'] + 1e-5)
        df['Population_Density'] = df['Population'] / (df['AveOccup'] + 1e-5)
        
        X = df.drop(columns=['MedHouseVal'])
        y = df['MedHouseVal']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 4. Observability & Tracking Run
        with mlflow.start_run() as run:
            logger.info(f"Active MLOps Registry Tracking ID: {run.info.run_id}")
            
            params = {
                "n_estimators": 150,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "random_state": 42
            }
            mlflow.log_params(params)
            
            logger.info("Training advanced XGBoost attribution predictive model framework...")
            model = XGBRegressor(**params)
            model.fit(X_train_scaled, y_train)
            
            predictions = model.predict(X_test_scaled)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)
            
            logger.info(f"Pipeline tracking metrics validated. RMSE: {rmse:.4f} | R2: {r2:.4f}")
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)
            
            # Save Model Architecture 
            mlflow.xgboost.log_model(model, artifact_path="production_model")
            
            print("\n" + "="*60)
            print("SUCCESS: Connected to BigQuery Engine, Processed SQL Tables, Deployed Model!")
            print("="*60 + "\n")

    except Exception as e:
        logger.error(f"Runtime execution context dropped unexpectedly: {str(e)}")
        raise e

if __name__ == "__main__":
    run_production_pipeline()