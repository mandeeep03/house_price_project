import pandas as pd 
from sklearn.preprocessing import StandardScaler,MinMaxScaler
import os


def load_processed_data(path="data/processed/house_prices_clean.csv"):
    
    try:
        df = pd.read_csv(path)
        print(f"Processed data loaded successfully from {path}")
        return df
    except FileNotFoundError:
        print(f"File not found at {path}")
        return None

def scale_features(df, columns, method="standard"):
    """Scale numeric features using Standard or MinMax Scaler."""
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError("method should be 'standard' or 'minmax'")

    df_scaled = df.copy()
    df_scaled[columns] = scaler.fit_transform(df[columns])
    print(f"Features scaled successfully using {method} scaling.")
    return df_scaled, scaler


def select_features(df, target="SalePrice", threshold=0.1):
    """Select features correlated with target variable above threshold."""
    corr = df.corr(numeric_only=True)[target].abs()
    selected = corr[corr > threshold].index.tolist()

    if target in selected:
        selected.remove(target)

    print(f"Selected features based on correlation with {target}: {selected}")
    return selected

def save_scaled_data(df, path="data/processed/house_prices_scaled.csv"):
    """Save the scaled and feature-engineered data."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Scaled data saved to {path}")


