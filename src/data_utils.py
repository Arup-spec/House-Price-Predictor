"""Data loading, combination, and initial inspection utilities.

This module is responsible for Phase 1 tasks:
1. Downloading/combining the raw Indian metropolitan city CSV files.
2. Safely loading `data/house_data.csv` with schema validation.
3. Producing an honest, factual inspection report (shape, dtypes,
   duplicates, disguised missing values, city overlaps, price anomalies).
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    CITY_COLUMN,
    CORE_NUMERIC_COLUMNS,
    DATASET_PATH,
    LOCATION_COLUMN,
    RAW_CITY_URLS,
    RAW_DATA_DIR,
    TARGET_COLUMN,
)


def download_and_combine_dataset(
    force_download: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path = DATASET_PATH,
    city_urls: Dict[str, str] = RAW_CITY_URLS,
) -> pd.DataFrame:
    """Download per-city Indian housing CSVs (if missing) and combine them.

    Parameters
    ----------
    force_download : bool
        If True, re-downloads raw CSV files even when they already exist locally.
    raw_dir : Path
        Directory where per-city CSV files are stored.
    output_path : Path
        Destination path for the combined `house_data.csv` file.
    city_urls : dict[str, str]
        Mapping of city name to raw CSV URL.

    Returns
    -------
    pd.DataFrame
        Combined dataset across all cities with a `City` column added.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    city_frames: List[pd.DataFrame] = []
    reference_columns: List[str] | None = None

    for city, url in city_urls.items():
        city_file = raw_dir / f"{city}.csv"
        if force_download or not city_file.exists():
            try:
                urllib.request.urlretrieve(url, city_file)
            except (urllib.error.URLError, OSError) as exc:
                raise RuntimeError(
                    f"Failed to download dataset for {city} from {url}: {exc}"
                ) from exc

        df_city = pd.read_csv(city_file)
        if reference_columns is None:
            reference_columns = list(df_city.columns)
        elif list(df_city.columns) != reference_columns:
            raise ValueError(
                f"Schema mismatch in {city_file.name}. "
                f"Expected {reference_columns}, got {list(df_city.columns)}."
            )

        df_city[CITY_COLUMN] = city
        city_frames.append(df_city)

    combined_df = pd.concat(city_frames, ignore_index=True)
    combined_df.to_csv(output_path, index=False)
    return combined_df


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the combined housing dataset from disk and validate required columns.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    ValueError
        If required columns are missing or the dataset is empty.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Run `python -m src.data_utils` first to download and combine it."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at '{path}' is empty.")

    required_cols = {TARGET_COLUMN, CITY_COLUMN, LOCATION_COLUMN, *CORE_NUMERIC_COLUMNS}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_cols)}. "
            "Update column names in `src/config.py` if using a custom dataset."
        )

    return df


def format_inr(amount: float) -> str:
    """Format a rupee amount into readable Indian units (Lakh / Crore)."""
    if amount >= 1e7:
        return f"INR {amount / 1e7:,.2f} Cr"
    if amount >= 1e5:
        return f"INR {amount / 1e5:,.2f} Lakh"
    return f"INR {amount:,.0f}"


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print a comprehensive, factual inspection summary of the dataset."""
    print("=" * 72)
    print("HOUSE PRICE PREDICTION DATASET — INITIAL INSPECTION REPORT")
    print("=" * 72)
    print(f"Rows x Columns       : {df.shape[0]:,} x {df.shape[1]}")
    print(f"Exact Duplicate Rows : {df.duplicated().sum():,} ({df.duplicated().mean() * 100:.1f}%)")
    print(f"Explicit NaN Values  : {int(df.isna().sum().sum()):,}")
    print(f"Data Types Summary   : {df.dtypes.value_counts().to_dict()}")

    print("\n--- City Distribution ---")
    for city, count in df[CITY_COLUMN].value_counts().items():
        city_df = df[df[CITY_COLUMN] == city]
        print(
            f"  {city:<10s}: {count:>5,} rows | "
            f"{city_df[LOCATION_COLUMN].nunique():>3d} locations | "
            f"Median Price: {format_inr(city_df[TARGET_COLUMN].median())}"
        )

    multi_city_locs = df.groupby(LOCATION_COLUMN)[CITY_COLUMN].nunique()
    overlap_count = int((multi_city_locs > 1).sum())
    print(f"\nUnique raw Location names         : {df[LOCATION_COLUMN].nunique():,}")
    print(f"Unique (City, Location) pairs     : {df.groupby([CITY_COLUMN, LOCATION_COLUMN]).ngroups:,}")
    print(f"Location names shared by 2+ cities: {overlap_count}")

    present_amenities = [col for col in AMENITY_COLUMNS if col in df.columns]
    if present_amenities:
        sentinel_rows = int((df[present_amenities] == AMENITY_MISSING_SENTINEL).any(axis=1).sum())
        print(
            f"\n--- Disguised Missing Values (sentinel = {AMENITY_MISSING_SENTINEL}) ---"
        )
        print(
            f"Rows with sentinel `{AMENITY_MISSING_SENTINEL}` in amenity cols: "
            f"{sentinel_rows:,} ({sentinel_rows / len(df) * 100:.1f}%)"
        )
        by_city = df.groupby(CITY_COLUMN)[present_amenities[0]].apply(
            lambda s: (s == AMENITY_MISSING_SENTINEL).mean() * 100
        )
        for city, pct in by_city.items():
            print(f"  {city:<10s}: {pct:>5.1f}% undisclosed/missing amenities")

    print("\n--- Core Numeric Summary ---")
    print(df[[TARGET_COLUMN, *CORE_NUMERIC_COLUMNS]].describe().round(2).to_string())

    pps = df[TARGET_COLUMN] / df["Area"]
    print("\n--- Price per Sq.Ft. Distribution (INR/sqft) ---")
    for q, val in pps.quantile([0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0]).items():
        print(f"  p{int(q * 100):>3d}: INR {val:>11,.0f} / sqft")

    print("\n--- Top 3 Highest Price/Sq.Ft. Records (Potential Anomalies) ---")
    temp = df.assign(PricePerSqFt=pps)
    print(
        temp.nlargest(3, "PricePerSqFt")[
            [CITY_COLUMN, LOCATION_COLUMN, TARGET_COLUMN, "Area", "No. of Bedrooms", "PricePerSqFt"]
        ].to_string(index=False)
    )

    print("\n--- Top 3 Lowest Price/Sq.Ft. Records (Potential Anomalies) ---")
    print(
        temp.nsmallest(3, "PricePerSqFt")[
            [CITY_COLUMN, LOCATION_COLUMN, TARGET_COLUMN, "Area", "No. of Bedrooms", "PricePerSqFt"]
        ].to_string(index=False)
    )
    print("=" * 72)


def main() -> None:
    """Entry point: ensure combined dataset exists and print inspection report."""
    try:
        if not DATASET_PATH.exists():
            print("Combined dataset not found. Downloading and combining city CSVs...")
            df = download_and_combine_dataset()
        else:
            df = load_dataset(DATASET_PATH)
        inspect_dataset(df)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
