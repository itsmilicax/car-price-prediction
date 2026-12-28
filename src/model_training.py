from pathlib import Path
import sys
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.append(str(Path(__file__).resolve().parent))
from data_preprocessing import (
    get_feature_columns,
    build_ordinal_preprocessor,
    load_and_split,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "features_cars.csv"
MODEL_PATH = BASE_DIR / "models" / "car_price_model.joblib"

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    numerical, categorical = get_feature_columns(df)

    preprocessor = build_ordinal_preprocessor(numerical, categorical)
    model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    print("Final model trained and saved.")
    print(f"Path: {MODEL_PATH}")
