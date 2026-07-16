import os
import logging
import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Engineering & Robust Error Handling Setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_production_pipeline():
    try:
        logger.info("Initializing End-to-End MLOps Pipeline...")
        
        # Set up local MLflow tracking environment
        mlflow.set_experiment("California_Housing_Production_Pipeline")
        
        # 2. Data Ingestion & EDA Simulation
        logger.info("Loading dataset...")
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        
        # 3. Feature Engineering (Tailoring to unique data characteristics)
        logger.info("Executing feature engineering pipelines...")
        df['Rooms_Per_Household'] = df['MedInc'] / (df['AveRooms'] + 1e-5) # Avoid division by zero
        df['Population_Density'] = df['Population'] / (df['AveOccup'] + 1e-5)
        
        X = df.drop(columns=['MedHouseVal'])
        y = df['MedHouseVal']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features for stability
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 4. Experimentation & Observability (MLflow Tracking)
        with mlflow.start_run() as run:
            logger.info(f"Active MLflow Run ID: {run.info.run_id}")
            
            # Model Hyperparameters
            params = {
                "n_estimators": 150,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "random_state": 42
            }
            
            # Log parameters to MLflow
            mlflow.log_params(params)
            
            # 5. Advanced Modeling Technique (XGBoost)
            logger.info("Training XGBoost Regressor model...")
            model = XGBRegressor(**params)
            model.fit(X_train_scaled, y_train)
            
            # Predictions & Evaluation
            predictions = model.predict(X_test_scaled)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)
            
            logger.info(f"Model Validation Complete. RMSE: {rmse:.4f} | R2: {r2:.4f}")
            
            # Log Metrics for observability dashboard
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)
            
            # 6. Model Reproducibility & Lineage (Saving the Model Artifact)
            logger.info("Logging model architecture to MLflow registry...")
            mlflow.xgboost.log_model(model, artifact_path="xgboost_production_model")
            
            print("\n" + "="*50)
            print(f"SUCCESS: Model trained and logged successfully!")
            print(f"Run 'mlflow ui' in your terminal to see the dashboard.")
            print("="*50 + "\n")

    except Exception as e:
        logger.error(f"Pipeline failed at runtime due to: {str(e)}")
        raise e

if __name__ == "__main__":
    run_production_pipeline()