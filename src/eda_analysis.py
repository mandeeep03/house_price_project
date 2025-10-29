import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid")

def load_processed_data(path="data/processed/house_prices_clean.csv"):
    try:
        df = pd.read_csv(path)
        print(f"Processed data loaded successfully from {path}")
        return df
    except FileNotFoundError:
        print(f"File not found at {path}")
        return None

def plot_correlation_matrix(df, save_path="reports/correlation_matrix.png"):
    plt.figure(figsize=(12, 10))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Correlation matrix saved at {save_path}")

def plot_price_distribution(df, target="SalePrice", save_path="reports/price_distribution.png"):
    plt.figure(figsize=(8,6))
    sns.histplot(df[target], kde=True, bins=30)
    plt.xlabel(target)
    plt.ylabel("Frequency")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Price distribution plot saved at {save_path}")

def plot_feature_relationships(df, features, target="SalePrice", save_dir="reports/feature_relationships/"):
    os.makedirs(save_dir, exist_ok=True)
    for f in features:
        plt.figure(figsize=(6,4))
        sns.scatterplot(data=df, x=f, y=target)
        plt.xlabel(f)
        plt.ylabel(target)
        plt.title(f"{f} vs {target}")
        save_path = os.path.join(save_dir, f"{f}_vs_{target}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Scatter plot saved at {save_path}")
