# src/clustering_model.py
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load processed data
df = pd.read_csv("data/processed/house_prices_clean.csv")

# Select numeric features for clustering
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
X = df[numeric_cols].drop(columns=["SalePrice"])  # remove target if needed

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train clustering model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# Save scaler and clustering model
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(kmeans, "models/clustering_model.pkl")
print("Clustering model and scaler saved to models/")
