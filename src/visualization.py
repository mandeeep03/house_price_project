# src/visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import joblib

sns.set(style="whitegrid")

def plot_actual_vs_predicted(model, df, target="SalePrice", save_path="reports/actual_vs_predicted.png"):
    X = df.drop(columns=[target])
    y_true = df[target]
    y_pred = model.predict(X)

    plt.figure(figsize=(8,6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Actual vs Predicted: {type(model).__name__}")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Actual vs Predicted plot saved at {save_path}")

def plot_feature_importance(model, feature_names, save_path="reports/feature_importance.png"):
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        feat_imp = pd.Series(importance, index=feature_names).sort_values(ascending=False)

        plt.figure(figsize=(10,6))
        sns.barplot(x=feat_imp.values, y=feat_imp.index)
        plt.title("Feature Importance")
        plt.xlabel("Importance")
        plt.ylabel("Features")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()
        print(f"Feature importance plot saved at {save_path}")
    else:
        print("Model does not have feature_importances_ attribute")

def plot_clusters_pca(df, cluster_labels, save_path="reports/cluster_pca.png"):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(df)

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=cluster_labels, palette="tab10")
    plt.title("Clusters Visualized with PCA")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Cluster PCA plot saved at {save_path}")
