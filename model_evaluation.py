from pathlib import Path
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parent))
from data_preprocessing import load_and_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "features_cars.csv"
MODEL_PATH = BASE_DIR / "models" / "car_price_model.joblib"
OUTPUT_PATH = BASE_DIR / "data" / "evaluation_examples.csv"

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("Final model evaluation")
    print(f"MAE:  ${mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2:   {r2:.4f}")

    examples = X_test.copy()
    examples["actual_price_usd"] = y_test.values
    examples["predicted_price_usd"] = predictions
    examples["absolute_error"] = (
        examples["actual_price_usd"] - examples["predicted_price_usd"]
    ).abs()

    examples[[
        "actual_price_usd", "predicted_price_usd", "absolute_error"
    ]].head(10).to_csv(OUTPUT_PATH, index=False)

    print("\nExample predictions:")
    print(examples[[
        "actual_price_usd", "predicted_price_usd", "absolute_error"
    ]].head(10).round(2).to_string(index=False))
