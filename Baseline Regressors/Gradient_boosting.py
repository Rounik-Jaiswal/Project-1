import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------
# Load dataset
# -------------------------
data = pd.read_csv("processed_data/final_route_hourly_with_holidays_and_hourly_profiles.csv")

# Ensure proper types
data['hour'] = data['hour'].astype(int)
data['is_weekend'] = data['is_weekend'].astype(int)
data['is_holiday'] = data['is_holiday'].astype(int)

# Encode day_of_week as categorical numeric feature
data['day_of_week'] = pd.Categorical(
    data['day_of_week'],
    categories=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],
    ordered=True
).codes

# -------------------------
# Feature selection
# -------------------------
feature_cols = [
    'route_id',
    'hour',
    'route_hour_population',
    'is_weekend',
    'is_holiday',
    'day_of_week'
]
target_col = 'expected_ridership_adj'

X = data[feature_cols]
y = data[target_col]

# -------------------------
# Train-test split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# Train Gradient Boosting Regressor
# -------------------------
model = GradientBoostingRegressor(
    n_estimators=50,        
    learning_rate=0.6,      
    max_depth=2,             
    subsample=0.8,           
    random_state=42
)

print("Training Gradient Boosting Regressor...")
model.fit(X_train, y_train)

# -------------------------
# Evaluate
# -------------------------
y_pred = model.predict(X_val)
mae = mean_absolute_error(y_val, y_pred)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
r2 = r2_score(y_val, y_pred)

print("\nGradient Boosting Results on Validation Set:")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R^2  : {r2:.4f}")

# Save predictions
results = pd.DataFrame({
    "actual": y_val,
    "predicted": y_pred
})
results.to_csv("Baseline Regressors/gradient_boosting_predictions.csv", index=False)
print("\nSaved predictions to gradient_boosting_predictions.csv")
