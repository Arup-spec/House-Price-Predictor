"""Data cleaning, feature engineering, and leak-free preprocessing pipeline.

Architecture
------------
1. `clean_base_dataset(df)`:
   - Removes exact duplicate rows (prevents duplicate leakage across splits).
   - Converts core columns to numeric and removes impossible rows
     (missing/non-positive Price, Area, or Bedrooms).
   - Never removes valid high-value luxury properties.
2. `split_dataset(df)`:
   - Separates features (X) and target (y = Price).
   - Performs a reproducible, city-stratified train/test split (80/20).
3. `filter_training_price_errors(X_train, y_train)`:
   - Optionally removes only extreme scraping/decimal-entry errors from
     the TRAINING fold (leaving the test fold untouched for honest evaluation).
4. `HousingFeatureEngineer`:
   - Stateless scikit-learn transformer performing row-wise domain engineering:
     * Decodes disguised missing values (`9 -> NaN`) in amenity columns.
     * Adds `AmenitiesDisclosed` indicator (captures MNAR missingness).
     * Creates `CityLocation` (`City - Location`) to resolve cross-city
       location-name collisions (e.g., Ashok Nagar, Whitefield).
     * Creates `AreaPerBedroom`, `TotalAmenities`, and `FurnishingScore`.
5. `build_preprocessing_pipeline()`:
   - Composes `HousingFeatureEngineer` + `ColumnTransformer` into a single
     Joblib-serializable `sklearn.pipeline.Pipeline` fit ONLY on training data.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    BINARY_STATUS_COLUMNS,
    CITY_COLUMN,
    CORE_NUMERIC_COLUMNS,
    FURNISHING_INDICATOR_COLUMNS,
    LOCATION_COLUMN,
    MIN_LOCATION_FREQUENCY,
    PPS_MAX_THRESHOLD,
    PPS_MIN_THRESHOLD,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_utils import load_dataset

# Engineered column groups produced by `HousingFeatureEngineer`
ENGINEERED_NUMERIC_COLUMNS = [
    *CORE_NUMERIC_COLUMNS,
    "AreaPerBedroom",
    "TotalAmenities",
    "FurnishingScore",
]
CITY_LOCATION_COLUMN = "CityLocation"
DISCLOSED_FLAG_COLUMN = "AmenitiesDisclosed"


def get_expected_input_columns() -> List[str]:
    """Return the exact raw feature column names expected at inference time."""
    return [
        CITY_COLUMN,
        LOCATION_COLUMN,
        *CORE_NUMERIC_COLUMNS,
        *BINARY_STATUS_COLUMNS,
        *AMENITY_COLUMNS,
    ]


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise, stateless feature engineering transformer for housing data.

    Because every operation depends only on a single property record (never on
    averages/counts across other rows), this transformer introduces zero data
    leakage and works identically on batch DataFrames and single-row predictions.
    """

    def __init__(
        self,
        amenity_columns: List[str] | None = None,
        furnishing_columns: List[str] | None = None,
        missing_sentinel: int = AMENITY_MISSING_SENTINEL,
    ) -> None:
        self.amenity_columns = amenity_columns
        self.furnishing_columns = furnishing_columns
        self.missing_sentinel = missing_sentinel

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "HousingFeatureEngineer":
        """No parameters to learn; record active amenity columns if present."""
        amenity_list = self.amenity_columns if self.amenity_columns is not None else AMENITY_COLUMNS
        furnishing_list = (
            self.furnishing_columns if self.furnishing_columns is not None else FURNISHING_INDICATOR_COLUMNS
        )
        self.active_amenities_ = [col for col in amenity_list if col in X.columns]
        self.active_furnishing_ = [col for col in furnishing_list if col in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning and domain feature creation."""
        df = X.copy()

        # Standardize text categoricals to avoid whitespace/case fragmentation
        city_series = df[CITY_COLUMN].astype(str).str.strip()
        loc_series = df[LOCATION_COLUMN].astype(str).str.strip()
        df[CITY_COLUMN] = city_series.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        df[LOCATION_COLUMN] = loc_series.replace({"": np.nan, "nan": np.nan, "None": np.nan})

        # Disambiguate locations that share names across different cities
        df[CITY_LOCATION_COLUMN] = (
            df[CITY_COLUMN].fillna("Unknown") + " - " + df[LOCATION_COLUMN].fillna("Unknown")
        )

        # Ensure numeric types for core fields
        for col in [*CORE_NUMERIC_COLUMNS, *BINARY_STATUS_COLUMNS]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Domain ratio: living space per bedroom (guard against zero/missing bedrooms)
        bedrooms_safe = df["No. of Bedrooms"].where(df["No. of Bedrooms"] > 0, np.nan)
        df["AreaPerBedroom"] = df["Area"] / bedrooms_safe

        # Decode sentinel `9 -> NaN` in amenity columns and add MNAR indicator
        active_amenities = getattr(self, "active_amenities_", [c for c in AMENITY_COLUMNS if c in df.columns])
        active_furnishing = getattr(
            self, "active_furnishing_", [c for c in FURNISHING_INDICATOR_COLUMNS if c in df.columns]
        )

        if active_amenities:
            for col in active_amenities:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace(self.missing_sentinel, np.nan)
            # 1 if at least one amenity field is genuinely known (0 or 1), else 0
            df[DISCLOSED_FLAG_COLUMN] = df[active_amenities].notna().any(axis=1).astype(int)
            df["TotalAmenities"] = df[active_amenities].sum(axis=1, min_count=1)
        else:
            df[DISCLOSED_FLAG_COLUMN] = 0
            df["TotalAmenities"] = np.nan

        if active_furnishing:
            df["FurnishingScore"] = df[active_furnishing].sum(axis=1, min_count=1)
        else:
            df["FurnishingScore"] = np.nan

        return df


def clean_base_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and physically impossible rows.

    Returns the cleaned DataFrame and a summary dict of rows removed.
    Valid high-value luxury properties are intentionally preserved.
    """
    initial_rows = len(raw_df)
    df = raw_df.copy()

    # Standardize text whitespace before checking duplicates
    for col in (CITY_COLUMN, LOCATION_COLUMN):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Ensure core columns are numeric
    for col in [TARGET_COLUMN, *CORE_NUMERIC_COLUMNS, *BINARY_STATUS_COLUMNS]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1. Remove exact duplicate listings BEFORE train/test split
    df = df.drop_duplicates()
    after_dedup = len(df)

    # 2. Remove rows with missing or non-positive core values / target
    valid_mask = (
        df[TARGET_COLUMN].notna()
        & (df[TARGET_COLUMN] > 0)
        & df["Area"].notna()
        & (df["Area"] > 0)
        & df["No. of Bedrooms"].notna()
        & (df["No. of Bedrooms"] > 0)
        & df[CITY_COLUMN].notna()
        & df[LOCATION_COLUMN].notna()
    )
    df = df.loc[valid_mask].reset_index(drop=True)
    after_validity = len(df)

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": initial_rows - after_dedup,
        "invalid_core_rows_removed": after_dedup - after_validity,
        "clean_rows": after_validity,
    }
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned data into reproducible, city-stratified train/test sets."""
    feature_cols = [col for col in get_expected_input_columns() if col in df.columns]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()

    stratify_col = X[CITY_COLUMN] if X[CITY_COLUMN].value_counts().min() >= 2 else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )


def filter_training_price_errors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    min_pps: float = PPS_MIN_THRESHOLD,
    max_pps: float = PPS_MAX_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.Series, int]:
    """Remove only extreme scraping/decimal errors from the training fold.

    Important:
    - Called strictly on `(X_train, y_train)` AFTER splitting so the test set
      remains a true, untouched out-of-sample benchmark.
    - Conservative bounds (`INR 800` to `INR 200,000` per sqft) preserve genuine
      luxury properties (e.g., Greater Kailash, Parel, Juhu, Richmond Town).
    """
    pps = y_train / X_train["Area"]
    keep_mask = (pps >= min_pps) & (pps <= max_pps)
    n_removed = int((~keep_mask).sum())
    return X_train.loc[keep_mask].reset_index(drop=True), y_train.loc[keep_mask].reset_index(drop=True), n_removed


def build_preprocessing_pipeline(
    available_columns: List[str] | None = None,
    min_location_frequency: int = MIN_LOCATION_FREQUENCY,
) -> Pipeline:
    """Build the complete, leak-free scikit-learn preprocessing Pipeline.

    Branches inside `ColumnTransformer`:
    - Numeric (`Area`, `No. of Bedrooms`, `AreaPerBedroom`, `TotalAmenities`,
      `FurnishingScore`): median imputation + StandardScaler.
    - Binary/Amenity (`Resale`, `AmenitiesDisclosed`, + 35 amenities):
      most-frequent imputation.
    - City (`City`): most-frequent imputation + OneHotEncoder (all 6 cities kept).
    - CityLocation (`City - Location`): most-frequent imputation + OneHotEncoder
      with `min_frequency` grouping to prevent high-cardinality overfitting.
    """
    cols_ref = set(available_columns) if available_columns is not None else set(get_expected_input_columns())
    active_amenities = [c for c in AMENITY_COLUMNS if c in cols_ref]
    active_binary = [c for c in BINARY_STATUS_COLUMNS if c in cols_ref] + [DISCLOSED_FLAG_COLUMN] + active_amenities

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    city_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    location_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_location_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, ENGINEERED_NUMERIC_COLUMNS),
            ("binary_amenities", binary_pipeline, active_binary),
            ("city", city_pipeline, [CITY_COLUMN]),
            ("city_location", location_pipeline, [CITY_LOCATION_COLUMN]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", HousingFeatureEngineer()),
            ("column_transformer", preprocessor),
        ]
    )


def verify_preprocessing() -> None:
    """Smoke-test the entire preprocessing pipeline and print factual diagnostics."""
    raw_df = load_dataset()
    clean_df, clean_stats = clean_base_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(clean_df)
    X_train_filt, y_train_filt, n_err_removed = filter_training_price_errors(X_train, y_train)

    pipeline = build_preprocessing_pipeline(list(X_train_filt.columns))
    X_train_tx = pipeline.fit_transform(X_train_filt, y_train_filt)
    X_test_tx = pipeline.transform(X_test)
    feature_names = pipeline.named_steps["column_transformer"].get_feature_names_out()

    print("=" * 72)
    print("PHASE 3: PREPROCESSING PIPELINE VERIFICATION")
    print("=" * 72)
    print(f"Initial raw rows               : {clean_stats['initial_rows']:,}")
    print(f"Exact duplicates removed       : {clean_stats['duplicates_removed']:,}")
    print(f"Invalid core rows removed      : {clean_stats['invalid_core_rows_removed']:,}")
    print(f"Clean rows before split        : {clean_stats['clean_rows']:,}")
    print(f"Train split (raw / filtered)   : {len(X_train):,} / {len(X_train_filt):,} (removed {n_err_removed} extreme PPS errors)")
    print(f"Test split (untouched)         : {len(X_test):,}")
    print(f"Transformed X_train shape      : {X_train_tx.shape}")
    print(f"Transformed X_test shape       : {X_test_tx.shape}")
    print(f"Any NaN in X_train_tx?         : {bool(np.isnan(X_train_tx).any())}")
    print(f"Any NaN in X_test_tx?          : {bool(np.isnan(X_test_tx).any())}")
    print(f"Total encoded features         : {len(feature_names)}")
    loc_enc = pipeline.named_steps["column_transformer"].named_transformers_["city_location"].named_steps["encoder"]
    n_loc_cols = len(loc_enc.get_feature_names_out([CITY_LOCATION_COLUMN]))
    print(f"CityLocation OHE cols (min={MIN_LOCATION_FREQUENCY}) : {n_loc_cols}")
    print("=" * 72)


if __name__ == "__main__":
    verify_preprocessing()
