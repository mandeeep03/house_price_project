# app/app.py
import streamlit as st
import pandas as pd
import joblib
import os

# ----------------------------
# Paths to models
# ----------------------------
RF_MODEL_PATH = "models/regression_model.pkl"
CLUSTER_MODEL_PATH = "models/clustering_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# ----------------------------
# Load models
# ----------------------------
@st.cache_resource
def load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    else:
        st.error(f"Model file not found at {path}")
        return None

reg_model = load_model(RF_MODEL_PATH)
cluster_model = load_model(CLUSTER_MODEL_PATH)
scaler = load_model(SCALER_PATH)

# ----------------------------
# Numeric features for scaling (for clustering)
# ----------------------------
NUMERIC_FEATURES = [
    "LotArea", "GrLivArea", "Bedrooms", "Bathrooms", "YearBuilt",
    "GarageArea", "PoolArea", "OverallQual", "OverallCond", "Fireplaces", "HouseAge"
]

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("House Price & Clustering App")

st.sidebar.header("Input House Features")

# Example inputs
def user_input_features():
    data = {
        "LotArea": st.sidebar.number_input("LotArea", value=10000),
        "GrLivArea": st.sidebar.number_input("GrLivArea", value=2000),
        "Bedrooms": st.sidebar.number_input("Bedrooms", value=3),
        "Bathrooms": st.sidebar.number_input("Bathrooms", value=2),
        "YearBuilt": st.sidebar.number_input("YearBuilt", value=1990),
        "GarageArea": st.sidebar.number_input("GarageArea", value=500),
        "PoolArea": st.sidebar.number_input("PoolArea", value=0),
        "OverallQual": st.sidebar.number_input("OverallQual", value=6),
        "OverallCond": st.sidebar.number_input("OverallCond", value=5),
        "Fireplaces": st.sidebar.number_input("Fireplaces", value=1),
        "HouseAge": st.sidebar.number_input("HouseAge", value=33),
        "Neighborhood_B": st.sidebar.checkbox("Neighborhood_B"),
        "Neighborhood_C": st.sidebar.checkbox("Neighborhood_C"),
        "Neighborhood_D": st.sidebar.checkbox("Neighborhood_D"),
        "Neighborhood_E": st.sidebar.checkbox("Neighborhood_E"),
        "Heating_Gas": st.sidebar.checkbox("Heating_Gas"),
        "Heating_Oil": st.sidebar.checkbox("Heating_Oil")
    }
    df = pd.DataFrame([data])
    return df

input_df = user_input_features()

# ----------------------------
# Regression Prediction
# ----------------------------
if reg_model:
    try:
        price_pred = reg_model.predict(input_df)[0]
        st.subheader("Predicted House Price")
        st.write(f"${price_pred:,.2f}")
    except Exception as e:
        st.error(f"Error in regression prediction: {e}")

# ----------------------------
# Clustering Prediction
# ----------------------------
if cluster_model and scaler:
    try:
        # Scale only numeric features
        scaled_input = scaler.transform(input_df[NUMERIC_FEATURES])
        cluster_label = cluster_model.predict(scaled_input)[0]
        st.subheader("Predicted Cluster")
        st.write(f"Cluster Label: {cluster_label}")
    except Exception as e:
        st.error(f"Error in clustering prediction: {e}")
