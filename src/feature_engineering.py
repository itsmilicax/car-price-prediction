from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "cleaned_cars.csv"
OUTPUT_PATH = BASE_DIR / "data" / "features_cars.csv"
CURRENT_YEAR = 2026

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["car_age"] = (CURRENT_YEAR - df["year"]).clip(lower=0)
    df["mileage_per_year"] = df["mileage_km"] / df["car_age"].replace(0, 1)
    df["engine_volume_liters"] = df["engine_volume_cm3"] / 1000
    df["is_newer_car"] = (df["year"] >= 2010).astype(int)
    df["is_high_mileage"] = (df["mileage_km"] >= 300_000).astype(int)
    df["brand_model"] = df["make"].astype(str) + "_" + df["model"].astype(str)

    return df

if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH)
    features = add_features(df)
    features.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved feature-engineered data to: {OUTPUT_PATH}")
    print("New features:", [
        "car_age", "mileage_per_year", "engine_volume_liters",
        "is_newer_car", "is_high_mileage", "brand_model"
    ])
