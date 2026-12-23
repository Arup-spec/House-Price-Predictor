"""Data cleaning, feature engineering, and leak-free preprocessing pipeline.

Architecture
------------
1. `clean_base_dataset(df)`:
   - Removes exact duplicate rows prior to splitting.
   - Enforces numeric core types and drops impossible non-positive rows.
   - Preserves valid high-value luxury properties.
2. `split_dataset(df)`:
   - Reproducible, city-stratified 80/20 split.
3. `filter_training_price_errors(X_train, y_train)`:
   - Removes only extreme scraping/decimal-entry errors from the TRAINING
     fold (`< 800` or `> 200,000` INR/sqft), leaving test data untouched.
4. `HousingFeatureEngineer`:
   - Stateless row-wise transformer:
     * Decodes disguised missing values (`9 -> NaN`) in amenity columns.
     * Adds `AmenitiesDisclosed` (MNAR indicator).
     * Creates `CityLocation` (`City - Location`) to fix cross-city collisions.
     * Creates `LogArea`, `AreaPerBedroom`, `BedroomDensity`, `TotalAmenities`,
       `AmenityRatio`, and `FurnishingScore` (furnishing proxy).
5. `build_preprocessing_pipeline()`:
   - Composes `HousingFeatureEngineer` + `ColumnTransformer` using:
     * Numeric scaling (`SimpleImputer(median)` + `StandardScaler`)
     * Binary/Amenity imputation (`SimpleImputer(most_frequent)`)
     * `City` one-hot encoding (`OneHotEncoder`)
     * `CityLocation` encoding (`TargetEncoder` with internal 5-fold cross-fitting
       for full 1,790-locality coverage without high-cardinality fragmentation,
       or `OneHotEncoder(min_frequency=...)` when requested for linear baselines).
"""

from __future__ import annotations

from typing import List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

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

ENGINEERED_NUMERIC_COLUMNS = [
    *CORE_NUMERIC_COLUMNS,
    "LogArea",
    "AreaPerBedroom",
    "BedroomDensity",
    "TotalAmenities",
    "AmenityRatio",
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


def compute_furnishing_proxy_label(property_details: dict) -> str:
    """Derive an honest furnishing proxy label from the 10 appliance/furniture items."""
    known_vals = [
        property_details.get(col, AMENITY_MISSING_SENTINEL)
        for col in FURNISHING_INDICATOR_COLUMNS
    ]
    disclosed = [v for v in known_vals if v in (0, 1)]
    if not disclosed:
        return "Undisclosed"
    score = sum(disclosed)
    if score >= 6:
        return f"Furnished Proxy ({score}/10 items)"
    if score >= 2:
        return f"Semi-Furnished Proxy ({score}/10 items)"
    return f"Unfurnished Proxy ({score}/10 items)"


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise, stateless feature engineering transformer for housing data."""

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
        """Record active amenity and furnishing columns present in input."""
        amenity_list = self.amenity_columns if self.amenity_columns is not None else AMENITY_COLUMNS
        furnishing_list = (
            self.furnishing_columns if self.furnishing_columns is not None else FURNISHING_INDICATOR_COLUMNS
        )
        self.active_amenities_ = [col for col in amenity_list if col in X.columns]
        self.active_furnishing_ = [col for col in furnishing_list if col in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning and domain feature engineering."""
        df = X.copy()

        city_series = df[CITY_COLUMN].astype(str).str.strip()
        loc_series = df[LOCATION_COLUMN].astype(str).str.strip()
        df[CITY_COLUMN] = city_series.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        df[LOCATION_COLUMN] = loc_series.replace({"": np.nan, "nan": np.nan, "None": np.nan})

        df[CITY_LOCATION_COLUMN] = (
            df[CITY_COLUMN].fillna("Unknown") + " - " + df[LOCATION_COLUMN].fillna("Unknown")
        )

        for col in [*CORE_NUMERIC_COLUMNS, *BINARY_STATUS_COLUMNS]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        area_safe = df["Area"].where(df["Area"] > 0, np.nan)
        bedrooms_safe = df["No. of Bedrooms"].where(df["No. of Bedrooms"] > 0, np.nan)

        df["LogArea"] = np.log1p(area_safe)
        df["AreaPerBedroom"] = area_safe / bedrooms_safe
        df["BedroomDensity"] = bedrooms_safe / (area_safe / 1000.0)

        active_amenities = getattr(self, "active_amenities_", [c for c in AMENITY_COLUMNS if c in df.columns])
        active_furnishing = getattr(
            self, "active_furnishing_", [c for c in FURNISHING_INDICATOR_COLUMNS if c in df.columns]
        )

        if active_amenities:
            for col in active_amenities:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace(self.missing_sentinel, np.nan)
            df[DISCLOSED_FLAG_COLUMN] = df[active_amenities].notna().any(axis=1).astype(int)
            df["TotalAmenities"] = df[active_amenities].sum(axis=1, min_count=1)
            df["AmenityRatio"] = df["TotalAmenities"] / float(len(active_amenities))
        else:
            df[DISCLOSED_FLAG_COLUMN] = 0
            df["TotalAmenities"] = np.nan
            df["AmenityRatio"] = np.nan

        if active_furnishing:
            df["FurnishingScore"] = df[active_furnishing].sum(axis=1, min_count=1)
        else:
            df["FurnishingScore"] = np.nan

        return df


def clean_base_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and physically impossible rows."""
    initial_rows = len(raw_df)
    df = raw_df.copy()

    for col in (CITY_COLUMN, LOCATION_COLUMN):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    for col in [TARGET_COLUMN, *CORE_NUMERIC_COLUMNS, *BINARY_STATUS_COLUMNS]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates()
    after_dedup = len(df)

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
    """Remove only extreme scraping/decimal errors from the training fold."""
    pps = y_train / X_train["Area"]
    keep_mask = (pps >= min_pps) & (pps <= max_pps)
    n_removed = int((~keep_mask).sum())
    return (
        X_train.loc[keep_mask].reset_index(drop=True),
        y_train.loc[keep_mask].reset_index(drop=True),
        n_removed,
    )


def build_preprocessing_pipeline(
    available_columns: List[str] | None = None,
    min_location_frequency: int = MIN_LOCATION_FREQUENCY,
    location_encoding: Literal["target", "ohe"] = "target",
) -> Pipeline:
    """Build a leak-free scikit-learn preprocessing Pipeline.

    Parameters
    ----------
    location_encoding : {"target", "ohe"}
        - `"target"` (default): Uses internal cross-fitted `TargetEncoder`
          for `CityLocation` (retains signal for all 1,790 localities in a
          compact ~52-feature space suitable for tree ensembles and SHAP).
        - `"ohe"`: Uses `OneHotEncoder(min_frequency=...)` (useful for linear
          baseline models).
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

    if location_encoding == "target":
        location_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    TargetEncoder(
                        target_type="continuous",
                        smooth="auto",
                        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                    ),
                ),
            ]
        )
    else:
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
    """Smoke-test the upgraded preprocessing pipeline."""
    raw_df = load_dataset()
    clean_df, clean_stats = clean_base_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(clean_df)
    X_train_filt, y_train_filt, n_err_removed = filter_training_price_errors(X_train, y_train)

    pipeline = build_preprocessing_pipeline(list(X_train_filt.columns), location_encoding="target")
    X_train_tx = pipeline.fit_transform(X_train_filt, np.log1p(y_train_filt))
    X_test_tx = pipeline.transform(X_test)
    feature_names = pipeline.named_steps["column_transformer"].get_feature_names_out()

    print("=" * 72)
    print("STAGE 2-3: UPGRADED PREPROCESSING PIPELINE VERIFICATION")
    print("=" * 72)
    print(f"Clean rows before split : {clean_stats['clean_rows']:,}")
    print(f"Train (filtered) / Test : {len(X_train_filt):,} / {len(X_test):,} (removed {n_err_removed} PPS errors)")
    print(f"Transformed shapes      : train={X_train_tx.shape}, test={X_test_tx.shape}")
    print(f"Any NaN in train / test : {bool(np.isnan(X_train_tx).any())} / {bool(np.isnan(X_test_tx).any())}")
    print(f"Feature count           : {len(feature_names)}")
    print("=" * 72)


if __name__ == "__main__":
    verify_preprocessing()
