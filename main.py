# main.py
from src.data_preprocessing import (
    load_data, handle_missing_values, convert_data_types,
    create_new_features, encode_features, save_processed_data
)
from src.eda_analysis import (
    load_processed_data, plot_correlation_matrix,
    plot_price_distribution, plot_feature_relationships
)
from src.feature_engineering import (
    scale_features, save_scaled_data
)
from src.clustering_model import train_clustering_model, perform_kmeans
from src.regression_model import train_regression_model
from src.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_clusters_pca
)
import joblib

def main():
    # ----------------------------
    # Module 1-5 (same as before)
    # ----------------------------
    raw_path = "data/raw/simulated_house_data.csv"
    processed_path = "data/processed/house_prices_clean.csv"

    df = load_data(raw_path)
    if df is None:
        return

    df = handle_missing_values(df)
    df = convert_data_types(df)
    df = create_new_features(df)
    df = encode_features(df)
    save_processed_data(df, processed_path)

    df_processed = load_processed_data(processed_path)
    if df_processed is None:
        return

    plot_correlation_matrix(df_processed)
    plot_price_distribution(df_processed)

    selected_features = [
        "LotArea", "GrLivArea", "Bedrooms", "Bathrooms", "YearBuilt",
        "GarageArea", "PoolArea", "OverallQual", "OverallCond", "Fireplaces"
    ]
    if selected_features := [f for f in selected_features if f in df_processed.columns]:
        plot_feature_relationships(df_processed, selected_features)

    # Feature scaling
    df_scaled, scaler = scale_features(
        df_processed,
        columns=df_processed.select_dtypes(include=['int64','float64']).columns.tolist()
    )
    save_scaled_data(df_scaled)

    # Clustering
    cluster_model, labels = perform_kmeans(df_scaled, k=5)
    df_scaled['Cluster'] = labels

    # Regression
    rf_model, rf_metrics = train_regression_model(df_scaled, model_type="rf")
    lin_model, lin_metrics = train_regression_model(df_scaled, model_type="linear")

    # ----------------------------
    # Module 6: Visualization
    # ----------------------------
    plot_actual_vs_predicted(rf_model, df_scaled)
    plot_feature_importance(rf_model, df_scaled.drop(columns=['SalePrice','Cluster']).columns)
    plot_clusters_pca(df_scaled.drop(columns=['SalePrice']), df_scaled['Cluster'])

if __name__ == "__main__":
    main()
