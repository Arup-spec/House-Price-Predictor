"""Historical real estate market analytics & drift utilities for EstateIQ.

Strictly operates on the verified deduplicated historical dataset (`house_data.csv`).
Never fabricates coordinates, trends, or live market prices.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    CITY_COLUMN,
    DATASET_PATH,
    FURNISHING_INDICATOR_COLUMNS,
    LOCATION_COLUMN,
    TARGET_COLUMN,
)
from src.data_utils import load_dataset
from src.preprocessing import clean_base_dataset


def _classify_furnishing_proxy(row_sum: float, is_disclosed: bool) -> str:
    if not is_disclosed:
        return "Undisclosed"
    if row_sum >= 6:
        return "Furnished Proxy (6+ items)"
    if row_sum >= 2:
        return "Semi-Furnished Proxy (2-5 items)"
    return "Unfurnished Proxy (0-1 items)"


def load_market_dataframe() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load deduplicated historical housing data enriched for interactive analytics."""
    raw_df = load_dataset(DATASET_PATH)
    clean_df, clean_stats = clean_base_dataset(raw_df)
    df = clean_df.copy()

    present_amenities = [c for c in AMENITY_COLUMNS if c in df.columns]
    present_furn = [c for c in FURNISHING_INDICATOR_COLUMNS if c in df.columns]

    if present_amenities:
        df[present_amenities] = df[present_amenities].replace(AMENITY_MISSING_SENTINEL, np.nan)
        df["AmenitiesDisclosed"] = df[present_amenities].notna().any(axis=1)
        df["AmenityCount"] = df[present_amenities].sum(axis=1, min_count=1)
    else:
        df["AmenitiesDisclosed"] = False
        df["AmenityCount"] = np.nan

    if present_furn:
        furn_sum = df[present_furn].sum(axis=1, min_count=1).fillna(0.0)
        df["FurnishingProxy"] = [
            _classify_furnishing_proxy(float(s), bool(d))
            for s, d in zip(furn_sum, df["AmenitiesDisclosed"])
        ]
    else:
        df["FurnishingProxy"] = "Undisclosed"

    df["PriceLakhs"] = df[TARGET_COLUMN] / 1e5
    df["PricePerSqFt"] = df[TARGET_COLUMN] / df["Area"]
    df["SaleType"] = np.where(df["Resale"] == 1, "Resale", "New Property")
    df["CityLocation"] = df[CITY_COLUMN].astype(str) + " - " + df[LOCATION_COLUMN].astype(str)

    mtime_utc = datetime.fromtimestamp(DATASET_PATH.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {
        **clean_stats,
        "dataset_modified_utc": mtime_utc,
        "unique_cities": int(df[CITY_COLUMN].nunique()),
        "unique_localities": int(df["CityLocation"].nunique()),
    }
    return df, meta


def filter_market_dataframe(
    df: pd.DataFrame,
    cities: List[str] | None = None,
    localities: List[str] | None = None,
    bhk_list: List[int] | None = None,
    sale_types: List[str] | None = None,
    price_range_lakhs: Tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Apply user-selected interactive market filters."""
    filtered = df
    if cities:
        filtered = filtered[filtered[CITY_COLUMN].isin(cities)]
    if localities:
        filtered = filtered[filtered[LOCATION_COLUMN].isin(localities)]
    if bhk_list:
        filtered = filtered[filtered["No. of Bedrooms"].isin(bhk_list)]
    if sale_types:
        filtered = filtered[filtered["SaleType"].isin(sale_types)]
    if price_range_lakhs is not None:
        low_l, high_l = price_range_lakhs
        filtered = filtered[(filtered["PriceLakhs"] >= low_l) & (filtered["PriceLakhs"] <= high_l)]
    return filtered


def compute_city_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute historical mean/median prices, counts, and price/sqft by city."""
    if df.empty:
        return pd.DataFrame()
    return (
        df.groupby(CITY_COLUMN, as_index=False)
        .agg(
            Listings=(TARGET_COLUMN, "count"),
            Avg_Price_Lakhs=("PriceLakhs", "mean"),
            Median_Price_Lakhs=("PriceLakhs", "median"),
            Median_Area_SqFt=("Area", "median"),
            Avg_Price_Per_SqFt=("PricePerSqFt", "mean"),
            Median_Price_Per_SqFt=("PricePerSqFt", "median"),
        )
        .round(2)
        .sort_values("Median_Price_Lakhs", ascending=False)
        .reset_index(drop=True)
    )


def compute_locality_rankings(df: pd.DataFrame, min_listings: int = 10) -> pd.DataFrame:
    """Compute stable locality-level median price and average price/sqft."""
    if df.empty:
        return pd.DataFrame()
    grouped = (
        df.groupby([CITY_COLUMN, LOCATION_COLUMN, "CityLocation"], as_index=False)
        .agg(
            Listings=(TARGET_COLUMN, "count"),
            Median_Price_Lakhs=("PriceLakhs", "median"),
            Avg_Price_Lakhs=("PriceLakhs", "mean"),
            Avg_Price_Per_SqFt=("PricePerSqFt", "mean"),
            Median_Price_Per_SqFt=("PricePerSqFt", "median"),
            Median_Area=("Area", "median"),
        )
        .round(2)
    )
    stable = grouped[grouped["Listings"] >= min_listings]
    return stable if not stable.empty else grouped


def compute_locality_bhk_heatmap(
    df: pd.DataFrame,
    city: str,
    top_n_localities: int = 20,
    min_listings: int = 5,
) -> pd.DataFrame:
    """Build a Locality x BHK median-price matrix (Lakhs) for heatmap plotting."""
    city_df = df[(df[CITY_COLUMN] == city) & (df["No. of Bedrooms"].between(1, 5))]
    if city_df.empty:
        return pd.DataFrame()

    loc_counts = city_df[LOCATION_COLUMN].value_counts()
    eligible = loc_counts[loc_counts >= min_listings].head(top_n_localities).index.tolist()
    if not eligible:
        eligible = loc_counts.head(top_n_localities).index.tolist()

    sub = city_df[city_df[LOCATION_COLUMN].isin(eligible)]
    pivot = sub.pivot_table(
        index=LOCATION_COLUMN,
        columns="No. of Bedrooms",
        values="PriceLakhs",
        aggfunc="median",
    ).round(1)
    pivot.columns = [f"{int(c)} BHK" for c in pivot.columns]
    return pivot.loc[eligible]


def compute_drift_report(
    market_df: pd.DataFrame,
    recent_predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare live prediction query distributions against training/historical data."""
    if recent_predictions_df.empty:
        return pd.DataFrame()

    rows = []
    for col, label in [("Area", "Area (sq. ft.)"), ("No. of Bedrooms", "Bedrooms (BHK)")]:
        if col in recent_predictions_df.columns and col in market_df.columns:
            ref = market_df[col].dropna()
            cur = pd.to_numeric(recent_predictions_df[col], errors="coerce").dropna()
            if cur.empty:
                continue
            ref_mean = float(ref.mean())
            ref_std = float(ref.std()) or 1.0
            cur_mean = float(cur.mean())
            z_shift = abs(cur_mean - ref_mean) / ref_std
            status = "Stable" if z_shift < 0.75 else ("Moderate Shift" if z_shift < 1.5 else "High Shift")
            rows.append(
                {
                    "Feature": label,
                    "Reference_Mean": round(ref_mean, 2),
                    "Reference_Median": round(float(ref.median()), 2),
                    "Live_Query_Mean": round(cur_mean, 2),
                    "Standardized_Shift_Z": round(z_shift, 2),
                    "Status": status,
                }
            )
    return pd.DataFrame(rows)
