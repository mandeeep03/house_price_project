import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import os

# 1. Load Data
def load_data(path):
    try:
        df = pd.read_csv(path)
        print(f"Data Loaded Successfully! {df.shape}")
        return df
    except FileNotFoundError:
        print(f"File Not Found : {path}")
        return None

# 2. Handle Missing Values
def handle_missing_values(df):
    
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    print("Missing values handled.")
    return df


# 3. Convert Data Types
def convert_data_types(df):
    if "YearBuilt" in df.columns:
        df["YearBuilt"] = df["YearBuilt"].astype(int)
    print("Data Type Converted Successfully !!!")
    return df

# 4. Create New Features
def create_new_features(df):
    if "YearBuilt" in df.columns:
        df["HouseAge"] = 2025 - df["YearBuilt"]
    print("New Feature Created !!!")
    return df

# 5. Encode Categorical Features
def encode_features(df):
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        print(f"Categorical Columns Encoded: {list(cat_cols)}")
    else:
        print("No Categorical Columns to encode !!!")
    return df

# 6. Save Processed Data
def save_processed_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Processed data saved to {path}")


