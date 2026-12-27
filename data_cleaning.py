from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "cars.csv"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_cars.csv"

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.rename(columns={
        "priceUSD": "price_usd",
        "mileage(kilometers)": "mileage_km",
        "volume(cm3)": "engine_volume_cm3",
    })

    # Remove exact duplicate rows.
    df = df.drop_duplicates()

    # Basic validity checks.
    df = df[df["price_usd"] >= 100]
    df = df[df["year"].between(1950, 2026)]
    df = df[df["mileage_km"] <= 2_000_000]

    # Extremely large engine volumes are treated as invalid/missing.
    df.loc[df["engine_volume_cm3"] > 10_000, "engine_volume_cm3"] = pd.NA

    # Standardize text values.
    text_columns = df.select_dtypes(include="object").columns
    for col in text_columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

    return df.reset_index(drop=True)

if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH)
    cleaned = clean_data(df)
    cleaned.to_csv(OUTPUT_PATH, index=False)

    print(f"Original rows: {len(df):,}")
    print(f"Cleaned rows: {len(cleaned):,}")
    print(f"Removed rows: {len(df) - len(cleaned):,}")
    print(f"Saved to: {OUTPUT_PATH}")
