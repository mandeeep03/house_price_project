# src/regression_model.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from numpy import sqrt
import joblib
import os

# Load processed data
df = pd.read_csv("data/processed/house_prices_clean.csv")

# Separate features and target
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Regression Model Performance:")

rmse = sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse:.2f}")

print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/regression_model.pkl")
print("Regression model saved to models/regression_model.pkl")
