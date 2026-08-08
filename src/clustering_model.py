import os

import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def perform_kmeans(X, k=3):
    """Fit KMeans on an already prepared feature matrix and return (model, labels)."""
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X)
    print(f"KMeans fitted with k={k}")
    return model, labels


def train_clustering_model(df, columns, k=3, model_dir="models"):
    """Scale the given columns, fit KMeans and persist both scaler and model."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[columns])
    model, labels = perform_kmeans(X_scaled, k=k)

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(model, os.path.join(model_dir, "clustering_model.pkl"))
    print(f"Clustering model and scaler saved to {model_dir}/")

    return model, scaler, labels
