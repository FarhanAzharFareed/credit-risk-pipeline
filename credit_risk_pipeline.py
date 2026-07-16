import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, mean_absolute_error, r2_score
import xgboost as xgb
import logging

# 1. SYSTEM INITIALIZATION & LOGGING
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_credit_data(n_samples=5000):
    """Generates a synthetic cloud-portable credit portfolio with default features."""
    logger.info(f"Generating {n_samples} banking customer profiles...")
    np.random.seed(42)
    
    # Core Risk Indicators (Features)
    income = np.random.normal(60000, 20000, n_samples).clip(20000, 200000)
    debt_to_income = np.random.beta(2, 5, n_samples) * 100 # DTI ratio percentage
    credit_score = np.random.normal(650, 70, n_samples).clip(300, 850)
    loan_amount = income * np.random.uniform(0.1, 0.5, n_samples)
    collateral_value = loan_amount * np.random.uniform(0.5, 1.5, n_samples)
    
    # Target 1: Probability of Default (PD) Logic - Higher DTI and low credit score defaults more
    pd_latent = -0.005 * credit_score + 0.04 * debt_to_income + np.random.normal(0, 1, n_samples)
    prob_default = 1 / (1 + np.exp(-pd_latent)) # Sigmoid transformation mapping
    is_default = (prob_default > 0.65).astype(int)
    
    # Target 2: Loss Given Default (LGD) Target - Actual loss proportion (0 to 1)
    # Bounded by collateral strength
    workout_lgd = (1.0 - (collateral_value / loan_amount) * 0.6) + np.random.normal(0, 0.1, n_samples)
    workout_lgd = np.clip(workout_lgd, 0.05, 0.95)
    
    # Target 3: Exposure at Default (EAD) Target - Outstanding balance multiplier
    ccf_factor = np.random.uniform(0.7, 0.95, n_samples)
    outstanding_ead = loan_amount * ccf_factor

    df = pd.DataFrame({
        'Income': income,
        'DTI': debt_to_income,
        'CreditScore': credit_score,
        'LoanAmount': loan_amount,
        'CollateralValue': collateral_value,
        'IsDefault': is_default,      # PD Target Variable
        'ActualLGD': workout_lgd,    # LGD Target Variable
        'ActualEAD': outstanding_ead  # EAD Target Variable
    })
    return df

# 2. DATA INGESTION & PIPELINE STAGING
data = generate_synthetic_credit_data()

# Isolate feature matrices for model building
X = data[['Income', 'DTI', 'CreditScore', 'LoanAmount', 'CollateralValue']]
y_pd = data['IsDefault']
y_lgd = data['ActualLGD']
y_ead = data['ActualEAD']

# Lock train/test splits (80/20 standard banking validation split)
X_train, X_test, y_train_pd, y_test_pd = train_test_split(X, y_pd, test_size=0.2, random_state=42)
_, _, y_train_lgd, y_test_lgd = train_test_split(X, y_lgd, test_size=0.2, random_state=42)
_, _, y_train_ead, y_test_ead = train_test_split(X, y_ead, test_size=0.2, random_state=42)

# Normalize continuous inputs to ensure mathematical scaling balance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. CORE 1: PROBABILITY OF DEFAULT (PD) MODELING
logger.info("Training regulatory-compliant Logistic Regression model for PD...")
pd_model = LogisticRegression(max_iter=1000)
pd_model.fit(X_train_scaled, y_train_pd)

# Validate separation accuracy via Area Under ROC Curve (AUC)
pd_preds = pd_model.predict_proba(X_test_scaled)[:, 1]
auc_score = roc_auc_score(y_test_pd, pd_preds)
logger.info(f"PD Model Validation - ROC-AUC Score: {auc_score:.4f}")

# 4. CORE 2: LOSS GIVEN DEFAULT (LGD) MODELING
logger.info("Training Advanced XGBoost Regressor model for LGD estimation...")
lgd_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
# Under risk protocols, LGD is trained on historical default profiles
default_mask_train = (y_train_pd == 1)
default_mask_test = (y_test_pd == 1)

lgd_model.fit(X_train_scaled[default_mask_train], y_train_lgd[default_mask_train])
lgd_preds = lgd_model.predict(X_test_scaled)
lgd_mae = mean_absolute_error(y_test_lgd[default_mask_test], lgd_preds[default_mask_test])
logger.info(f"LGD Model Validation - Mean Absolute Error: {lgd_mae:.4f}")

# 5. CORE 3: EXPOSURE AT DEFAULT (EAD) MODELING
logger.info("Training Linear Regression framework for EAD estimation...")
ead_model = LinearRegression()
ead_model.fit(X_train_scaled, y_train_ead)
ead_preds = ead_model.predict(X_test_scaled)
ead_r2 = r2_score(y_test_ead, ead_preds)
logger.info(f"EAD Model Validation - R-squared (R2) Accuracy: {ead_r2:.4f}")

# 6. RISK SYNTHESIS: EXPECTED LOSS (EL) CALCULATION
logger.info("Synthesizing parameters into the Basel III Expected Loss Framework...")
# Generate predictions for the complete out-of-sample testing partition
predicted_pd = pd_model.predict_proba(X_test_scaled)[:, 1]
predicted_lgd = lgd_model.predict(X_test_scaled)
predicted_ead = ead_model.predict(X_test_scaled)

# Mathematical Basel Formula: Expected Loss = PD * LGD * EAD
calculated_el = predicted_pd * predicted_lgd * predicted_ead

# Build production audit trail report
risk_summary_df = pd.DataFrame({
    'CustomerID': X_test.index,
    'Predicted_PD (%)': predicted_pd * 100,
    'Predicted_LGD (%)': predicted_lgd * 100,
    'Predicted_EAD (INR)': predicted_ead,
    'Expected_Loss (INR)': calculated_el
})

print("\n" + "="*60)
print("             CREDIT RISK AUDIT MATRIX SUMMARY (TEST DATA)")
print("="*60)
print(risk_summary_df.head(10).to_string(index=False, formatters={
    'Predicted_PD (%)': '{:,.2f}%'.format,
    'Predicted_LGD (%)': '{:,.2f}%'.format,
    'Predicted_EAD (INR)': '₹{:,.2f}'.format,
    'Expected_Loss (INR)': '₹{:,.2f}'.format
}))
print("="*60)
logger.info("Credit risk engineering pipeline executed successfully.")