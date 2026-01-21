import argparse
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    mae_test = mean_absolute_error(y_test, y_test_pred)

    return rmse_train, rmse_test, mae_test


def main(args):
    # Load data
    data = pd.read_csv(args.data)

    # Target and features
    X = data.drop("median_house_value", axis=1)
    y = data["median_house_value"]

    # Identify numeric & categorical columns
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    # Preprocessing
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", pd.get_dummies)
    ])

    # One-hot encoding manually for simplicity
    X = pd.get_dummies(X, drop_first=True)

    # Handle missing values
    X.fillna(X.mean(), inplace=True)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    # Models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=args.alpha),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42)
    }

    results = []

    for name, model in models.items():
        rmse_train, rmse_test, mae_test = evaluate_model(
            model, X_train, X_test, y_train, y_test
        )
        results.append([name, rmse_train, rmse_test, mae_test])

    # Display results
    results_df = pd.DataFrame(
        results,
        columns=["Model", "RMSE (Train)", "RMSE (Test)", "MAE (Test)"]
    )

    print("\nModel Comparison:\n")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--model", type=str, default="ridge")
    parser.add_argument("--alpha", type=float, default=1.0)

    args = parser.parse_args()
    main(args)
