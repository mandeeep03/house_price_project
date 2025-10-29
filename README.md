
# Module 1: Data Preprocessing Guide

## 📚 Overview
Data preprocessing is the **first and most critical step** in any data science or machine learning project. It ensures that your dataset is clean, consistent, and ready for modeling. This guide covers the complete preprocessing pipeline from loading raw data to saving processed datasets.

---

## 🎯 What You'll Learn

This module teaches you how to:
- ✅ Load datasets from CSV files
- ✅ Handle missing values intelligently
- ✅ Convert and validate data types
- ✅ Create meaningful features through feature engineering
- ✅ Encode categorical variables for ML models
- ✅ Save processed data for reproducibility

---

## 📋 Table of Contents

1. [Load Raw Data](#1️⃣-load-raw-data)
2. [Handle Missing Values](#2️⃣-handle-missing-values)
3. [Convert Data Types](#3️⃣-convert-data-types)
4. [Create New Features](#4️⃣-create-new-features)
5. [Encode Categorical Variables](#5️⃣-encode-categorical-variables)
6. [Save Processed Data](#6️⃣-save-processed-data)
7. [Summary Table](#7️⃣-summary-table)

---

## 1️⃣ Load Raw Data

**Purpose:**  
Load the dataset from CSV or other sources into Python for analysis.

**Code Example:**
```python
import pandas as pd

def load_data(path):
    try:
        df = pd.read_csv(path)
        print(f"Data Loaded Successfully! {df.shape}")
        return df
    except FileNotFoundError:
        print(f"File Not Found: {path}")
        return None
```

**💡 Theory:**
- Raw data exists externally; Python cannot process it until loaded
- `pd.read_csv()` converts a CSV into a pandas DataFrame

**🔍 Analogy:**
Receiving raw ingredients in the kitchen before cooking.

**⚠️ Caveats:**
- File may not exist → handle exceptions
- Large files may require chunked reading

---

## 2️⃣ Handle Missing Values

**Purpose:**  
Fill or impute missing values in numeric or categorical columns.

**Code Example:**
```python
def handle_missing_values(df):
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("Missing Values Handled!")
    return df
```

**💡 Theory:**
- Numeric missing values → fill with median (robust to outliers)
- Categorical missing values → fill with mode (most frequent)

**🔍 Analogy:**
If a recipe is missing one egg, replace it with the average used in other recipes.

**⚠️ Caveats:**
- Too much imputation can introduce bias
- Time-series or dependent data may need advanced imputation

---

## 3️⃣ Convert Data Types

**Purpose:**  
Ensure columns have correct data types (numeric, categorical, datetime).

**Code Example:**
```python
def convert_data_types(df):
    if "YearBuilt" in df.columns:
        df["YearBuilt"] = df["YearBuilt"].astype(int)
    print("Data Type Converted Successfully!")
    return df
```

**💡 Theory:**
Some numeric columns may be read as strings. Correct types are required for math operations.

**🔍 Analogy:**
Converting ounces to grams for proper measurements in a recipe.

**⚠️ Caveats:**
Invalid entries may crash the pipeline. Always check data integrity before converting.

---

## 4️⃣ Create New Features

**Purpose:**  
Generate additional useful features from existing data to improve model performance.

**Code Example:**
```python
def create_new_features(df):
    if "YearBuilt" in df.columns:
        df["HouseAge"] = 2025 - df["YearBuilt"]
    print("New Feature Created!")
    return df
```

**💡 Theory:**
Feature engineering creates variables that make patterns easier for models to learn.

**🔍 Analogy:**
Mixing ingredients (flour + sugar) to make dough for baking.

**⚠️ Caveats:**
- Too many new features can cause overfitting
- Always handle missing values before creating features

---

## 5️⃣ Encode Categorical Variables

**Purpose:**  
Convert text/categorical columns into numerical format so machine learning models can process them.

**Code Example:**
```python
def encode_features(df):
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        print(f"Categorical Columns Encoded: {list(cat_cols)}")
    else:
        print("No Categorical Columns to encode!")
    return df
```

**💡 Theory:**
- One-Hot Encoding creates new columns for each category with 0/1 values
- Drop the first column (`drop_first=True`) to avoid redundancy in linear models

**🔍 Analogy:**
Converting ingredients into machine-readable codes for a robot chef.

**⚠️ Caveats:**
- High-cardinality columns create many new columns
- Tree-based models may not require encoding

---

## 6️⃣ Save Processed Data

**Purpose:**  
Save the cleaned and preprocessed dataset for future use.

**Code Example:**
```python
import os

def save_processed_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Processed data saved to {path}")
```

**💡 Theory:**
Ensures reproducibility; avoids re-running preprocessing.

**🔍 Analogy:**
Packing baked cookies in labeled boxes for storage or delivery.

**⚠️ Caveats:**
- Large datasets → CSV may be slow; consider Parquet for efficiency
- `index=False` avoids saving row numbers unless needed

---

## 7️⃣ Summary Table

| Step | Purpose | Analogy | Caveats |
|------|---------|---------|---------|
| **Load Data** | Load CSV into Python | Receive ingredients | File may be missing, large files |
| **Handle Missing Values** | Fill missing data | Replace missing eggs in recipe | Imputation may introduce bias |
| **Convert Data Types** | Ensure correct data types | Convert units (grams/oz) | Invalid entries can crash |
| **Create New Features** | Add meaningful variables | Mix ingredients to make dough | Too many features → overfitting |
| **Encode Categorical** | Convert text → numbers | Robot-readable codes | High cardinality → many columns |
| **Save Processed Data** | Store cleaned dataset | Pack cookies in boxes | Large files → slow |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy
```

### Basic Usage
```python
# Complete preprocessing pipeline
df = load_data('data/raw_data.csv')
df = handle_missing_values(df)
df = convert_data_types(df)
df = create_new_features(df)
df = encode_features(df)
save_processed_data(df, 'data/processed_data.csv')
```

---

## 📖 Best Practices

1. **Always backup raw data** before preprocessing
2. **Document your preprocessing steps** for reproducibility
3. **Validate data** at each step to catch errors early
4. **Use version control** for your preprocessing scripts
5. **Split train/test** before preprocessing to avoid data leakage

---

## 🤝 Contributing

Feel free to suggest improvements or report issues!

---

## 📝 License

This guide is provided for educational purposes.

---

**Happy Preprocessing! 🎉**
 ┌────────────────────────┐
 │   data/raw/ (CSV)      │
 │ simulated_house_data.csv│
 └────────────┬───────────┘
              │
              ▼
 ┌────────────────────────┐
 │ MODULE 1: Data          │
 │ Preprocessing            │
 │ (data_preprocessing.py)  │
 └────────────┬───────────┘
              │
              ▼
 ┌────────────────────────┐
 │ MODULE 2: Exploratory   │
 │ Data Analysis (EDA)     │
 │ (eda_analysis.py)       │
 └────────────┬───────────┘
              │
              ▼
 ┌────────────────────────┐
 │ MODULE 3: Feature       │
 │ Engineering             │
 │ (feature_engineering.py)│
 └────────────┬───────────┘
              │
              ▼
 ┌────────────────────────┐
 │ MODULE 4: Model         │
 │ Training (Next Step)    │
 │ regression/clustering   │
 └────────────────────────┘

