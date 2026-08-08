from src.data_preprocessing import (
    load_data, handle_missing_values, convert_data_types,
    create_new_features, encode_features, save_processed_data
)
from src.eda_analysis import (
    load_processed_data, plot_correlation_matrix,
    plot_price_distribution, plot_feature_relationships
)
from src.clustering_model import train_clustering_model
from src.regression_model import train_regression_model
from src.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_clusters_pca
)

RAW_PATH = "data/raw/simulated_house_data.csv"
PROCESSED_PATH = "data/processed/house_prices_clean.csv"

CLUSTER_FEATURES = [
    "LotArea", "GrLivArea", "Bedrooms", "Bathrooms", "YearBuilt",
    "GarageArea", "PoolArea", "OverallQual", "OverallCond", "Fireplaces",
    "HouseAge",
]


def main():
    df = load_data(RAW_PATH)
    if df is None:
        print("Generate the sample dataset first: python scripts/generate_sample_data.py")
        return
    df = handle_missing_values(df)
    df = convert_data_types(df)
    df = create_new_features(df)
    df = encode_features(df)
    save_processed_data(df, PROCESSED_PATH)

    df_processed = load_processed_data(PROCESSED_PATH)
    if df_processed is None:
        return

    plot_correlation_matrix(df_processed)
    plot_price_distribution(df_processed)
    plot_feature_relationships(
        df_processed,
        [f for f in CLUSTER_FEATURES if f in df_processed.columns and f != "HouseAge"],
    )

    cluster_model, scaler, labels = train_clustering_model(
        df_processed, columns=CLUSTER_FEATURES, k=5
    )

    rf_model, _ = train_regression_model(
        df_processed, model_type="rf", save_path="models/regression_model.pkl"
    )
    train_regression_model(df_processed, model_type="linear")

    plot_actual_vs_predicted(rf_model, df_processed)
    plot_feature_importance(rf_model, df_processed.drop(columns=["SalePrice"]).columns)
    plot_clusters_pca(scaler.transform(df_processed[CLUSTER_FEATURES]), labels)


if __name__ == "__main__":
    main()
