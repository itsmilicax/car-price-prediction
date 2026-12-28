from pathlib import Path
import sys
import time
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parent))
from data_preprocessing import (
    get_feature_columns,
    build_onehot_preprocessor,
    build_ordinal_preprocessor,
    load_and_split,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "features_cars.csv"
OUTPUT_PATH = BASE_DIR / "data" / "model_comparison.csv"

def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test):
    start = time.time()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    return {
        "model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
        "training_seconds": time.time() - start,
    }

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    numerical, categorical = get_feature_columns(pd.read_csv(DATA_PATH))

    onehot = build_onehot_preprocessor(numerical, categorical)
    ordinal = build_ordinal_preprocessor(numerical, categorical)

    models = [
        ("Ridge Regression", Pipeline([
            ("preprocessor", onehot),
            ("model", Ridge(alpha=10)),
        ])),
        ("Decision Tree", Pipeline([
            ("preprocessor", onehot),
            ("model", DecisionTreeRegressor(
                max_depth=18, min_samples_leaf=5, random_state=42
            )),
        ])),
        ("Random Forest", Pipeline([
            ("preprocessor", onehot),
            ("model", RandomForestRegressor(
                n_estimators=30, max_depth=18, min_samples_leaf=5,
                random_state=42, n_jobs=-1
            )),
        ])),
        ("HistGradientBoosting", Pipeline([
            ("preprocessor", ordinal),
            ("model", HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.08,
                max_leaf_nodes=31, l2_regularization=1.0,
                random_state=42
            )),
        ])),
    ]

    results = []
    for name, model in models:
        result = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(result)
        print(
            f"{name}: MAE={result['MAE']:.2f}, "
            f"RMSE={result['RMSE']:.2f}, R2={result['R2']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(OUTPUT_PATH, index=False)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_PATH}")
