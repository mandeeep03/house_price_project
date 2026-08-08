import os

import joblib
from numpy import sqrt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def train_regression_model(df, target="SalePrice", model_type="rf", save_path=None):
    """Train a regression model on df and return (model, metrics)."""
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_type == "linear":
        model = LinearRegression()
    else:
        raise ValueError("model_type should be 'rf' or 'linear'")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "rmse": float(sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }
    print(f"[{model_type}] RMSE: {metrics['rmse']:.2f}  R2: {metrics['r2']:.2f}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)
        print(f"Regression model saved to {save_path}")

    return model, metrics
