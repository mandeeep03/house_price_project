# House Price Prediction & Clustering

An end-to-end machine learning project on house sales data: preprocessing, EDA,
feature scaling, KMeans clustering, regression models, and a Streamlit app that
predicts a price and a market segment for a house you describe.

## What it does

1. **Preprocess** — fills missing values, fixes dtypes, derives `HouseAge`,
   one-hot encodes `Neighborhood` and `Heating`
2. **EDA** — correlation matrix, sale price distribution, feature-vs-price scatter plots
   (written to `reports/`)
3. **Cluster** — standard-scales the numeric features and fits KMeans (k=5) to segment houses
4. **Regress** — trains a Random Forest and a Linear Regression, reports RMSE and R²
5. **Visualise** — actual vs predicted, feature importance, clusters in PCA space
6. **Serve** — a Streamlit app loads the saved models and predicts price + cluster from
   sidebar inputs

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit.

## Prerequisites

- Python 3.11+ (the pinned `numpy`/`pandas` versions require it)

## Getting started

```bash
git clone https://github.com/mandeeep03/house_price_project.git
cd house_price_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. create the dataset (the real CSV is not committed)
python scripts/generate_sample_data.py

# 2. run the full pipeline: preprocessing -> EDA -> clustering -> regression -> plots
python main.py

# 3. explore the models in the browser
streamlit run app/app.py
```

`main.py` writes the processed dataset to `data/processed/`, the fitted models to
`models/` (`regression_model.pkl`, `clustering_model.pkl`, `scaler.pkl`) and all charts
to `reports/`. The Streamlit app needs those model files, so run `main.py` first.

## Sample data

`data/` and `models/` are gitignored, so the repo ships a generator instead of the
dataset. `scripts/generate_sample_data.py` writes a reproducible (seeded) simulated
dataset of 1,500 houses with a realistic price relationship:

```bash
python scripts/generate_sample_data.py --rows 5000 --seed 7
```

Columns: `LotArea`, `GrLivArea`, `Bedrooms`, `Bathrooms`, `YearBuilt`, `GarageArea`,
`PoolArea`, `OverallQual`, `OverallCond`, `Fireplaces`, `Neighborhood`, `Heating`,
`SalePrice`. To use a real dataset instead, place a CSV with those columns at
`data/raw/simulated_house_data.csv`.

## Results on the sample data

| Model | RMSE | R² |
| --- | --- | --- |
| Linear Regression | ~20,500 | 0.93 |
| Random Forest | ~31,000 | 0.85 |

(Linear regression wins here because the simulated prices are generated from a linear
relationship — on real data the tree model typically closes the gap.)

## Project structure

```
main.py                          Runs the whole pipeline
scripts/generate_sample_data.py  Creates data/raw/simulated_house_data.csv
src/
  data_preprocessing.py          Loading, cleaning, feature creation, encoding
  eda_analysis.py                Correlation, distribution and relationship plots
  feature_engineering.py         Scaling and feature selection helpers
  clustering_model.py            KMeans training, saves scaler + model
  regression_model.py            Random Forest / Linear Regression training
  visualization.py               Model and cluster plots
app/app.py                       Streamlit prediction UI
reports/                         Generated charts
```
