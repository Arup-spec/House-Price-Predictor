"""Unit tests for preprocessing, feature engineering, and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import AMENITY_MISSING_SENTINEL
from src.preprocessing import (
    HousingFeatureEngineer,
    build_preprocessing_pipeline,
    clean_base_dataset,
    compute_furnishing_proxy_label,
    filter_training_price_errors,
)


def test_feature_engineer_decodes_sentinel_and_creates_domain_features() -> None:
    """Verify sentinel `9 -> NaN`, `LogArea`, `BedroomDensity`, and `CityLocation`."""
    sample_df = pd.DataFrame(
        [
            {
                "City": " Mumbai ",
                "Location": "Andheri West",
                "Area": 1000,
                "No. of Bedrooms": 2,
                "Resale": 1,
                "CarParking": 1,
                "Gymnasium": 0,
            },
            {
                "City": "Kolkata",
                "Location": "New Town",
                "Area": 900,
                "No. of Bedrooms": 2,
                "Resale": 0,
                "CarParking": AMENITY_MISSING_SENTINEL,
                "Gymnasium": AMENITY_MISSING_SENTINEL,
            },
        ]
    )
    engineer = HousingFeatureEngineer(amenity_columns=["CarParking", "Gymnasium"], furnishing_columns=[])
    tx = engineer.fit_transform(sample_df)

    assert tx.loc[0, "CityLocation"] == "Mumbai - Andheri West"
    assert tx.loc[0, "AreaPerBedroom"] == pytest.approx(500.0)
    assert tx.loc[0, "BedroomDensity"] == pytest.approx(2.0)
    assert tx.loc[0, "LogArea"] == pytest.approx(np.log1p(1000.0))
    assert tx.loc[0, "AmenitiesDisclosed"] == 1
    assert tx.loc[0, "TotalAmenities"] == pytest.approx(1.0)
    assert tx.loc[0, "AmenityRatio"] == pytest.approx(0.5)

    assert tx.loc[1, "AmenitiesDisclosed"] == 0
    assert np.isnan(tx.loc[1, "CarParking"])
    assert np.isnan(tx.loc[1, "TotalAmenities"])


def test_clean_base_dataset_removes_duplicates_and_invalid_rows() -> None:
    """Exact duplicates and non-positive core values must be cleaned."""
    raw = pd.DataFrame(
        [
            {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "Resale": 0, "Price": 8_000_000},
            {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "Resale": 0, "Price": 8_000_000},
            {"City": "Delhi", "Location": "Saket", "Area": -50, "No. of Bedrooms": 2, "Resale": 0, "Price": 8_000_000},
        ]
    )
    cleaned, stats = clean_base_dataset(raw)
    assert stats["duplicates_removed"] == 1
    assert stats["invalid_core_rows_removed"] == 1
    assert len(cleaned) == 1


def test_filter_training_price_errors_preserves_valid_luxury_homes() -> None:
    """Valid luxury listings within [800, 200k] INR/sqft must not be dropped."""
    X = pd.DataFrame(
        [
            {"City": "Delhi", "Location": "Greater Kailash", "Area": 2400},  # 136k/sqft -> keep
            {"City": "Delhi", "Location": "Mahavir Enclave", "Area": 450},   # 755k/sqft -> drop
            {"City": "Kolkata", "Location": "New Town", "Area": 10000},      # 241/sqft -> drop
        ]
    )
    y = pd.Series([327_800_000, 340_000_000, 2_410_000])
    Xf, yf, n_removed = filter_training_price_errors(X, y)
    assert n_removed == 2
    assert len(Xf) == 1
    assert Xf.iloc[0]["Location"] == "Greater Kailash"


def test_furnishing_proxy_label_classification() -> None:
    """Verify furnishing proxy levels from disclosed appliance counts."""
    assert compute_furnishing_proxy_label({}) == "Undisclosed"
    assert "Semi-Furnished" in compute_furnishing_proxy_label({"AC": 1, "Wardrobe": 1, "TV": 0})


def test_preprocessing_pipeline_handles_unseen_location_without_nans() -> None:
    """TargetEncoder pipeline must emit zero NaNs on unseen test locations."""
    X_tr = pd.DataFrame(
        [
            {"City": "Mumbai", "Location": "Andheri West", "Area": 1000 + i * 50, "No. of Bedrooms": 2, "Resale": i % 2, "CarParking": i % 2, "AC": i % 2}
            for i in range(12)
        ]
    )
    y_tr = pd.Series([10_000_000 + i * 400_000 for i in range(12)])
    pipe = build_preprocessing_pipeline(list(X_tr.columns), location_encoding="target")
    X_tr_tx = pipe.fit_transform(X_tr, np.log1p(y_tr))
    X_te_tx = pipe.transform(
        pd.DataFrame([{"City": "Mumbai", "Location": "Brand New Suburb", "Area": 1300, "No. of Bedrooms": 3, "Resale": 0, "CarParking": 1, "AC": 9}])
    )
    assert not np.isnan(X_tr_tx).any()
    assert not np.isnan(X_te_tx).any()
