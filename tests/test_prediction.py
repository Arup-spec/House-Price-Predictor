"""Unit tests for preprocessing, input validation, and saved-model inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import AMENITY_MISSING_SENTINEL, METADATA_PATH, MODEL_PATH
from src.predict import HousePricePredictor, predict_house_price, validate_property_input
from src.preprocessing import HousingFeatureEngineer


def test_feature_engineer_decodes_sentinel_and_city_location() -> None:
    """Verify sentinel `9 -> NaN`, `AmenitiesDisclosed`, and `CityLocation` logic."""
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
    engineer = HousingFeatureEngineer(
        amenity_columns=["CarParking", "Gymnasium"],
        furnishing_columns=[],
    )
    transformed = engineer.fit_transform(sample_df)

    assert transformed.loc[0, "CityLocation"] == "Mumbai - Andheri West"
    assert transformed.loc[0, "AreaPerBedroom"] == pytest.approx(500.0)
    assert transformed.loc[0, "AmenitiesDisclosed"] == 1
    assert transformed.loc[0, "TotalAmenities"] == pytest.approx(1.0)

    assert transformed.loc[1, "AmenitiesDisclosed"] == 0
    assert np.isnan(transformed.loc[1, "CarParking"])
    assert np.isnan(transformed.loc[1, "TotalAmenities"])


def test_validate_property_input_defaults_omitted_amenities() -> None:
    """Omitted optional amenities must default to sentinel `9` (undisclosed)."""
    validated = validate_property_input(
        {
            "City": "Bangalore",
            "Location": "Whitefield",
            "Area": 1350,
            "No. of Bedrooms": 3,
        }
    )
    assert validated["City"] == "Bangalore"
    assert validated["Resale"] == 0
    assert validated["CarParking"] == AMENITY_MISSING_SENTINEL
    assert validated["SwimmingPool"] == AMENITY_MISSING_SENTINEL


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"Location": "Whitefield", "Area": 1200, "No. of Bedrooms": 2},  # missing City
        {"City": "", "Location": "Whitefield", "Area": 1200, "No. of Bedrooms": 2},  # empty City
        {"City": "Delhi", "Location": "Saket", "Area": -500, "No. of Bedrooms": 2},  # negative Area
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 0},  # 0 bedrooms
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2.5},  # fractional bedrooms
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "Resale": 2},  # invalid resale
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "CarParking": 5},  # invalid amenity
    ],
)
def test_validate_property_input_rejects_invalid_values(bad_payload: dict) -> None:
    """Invalid inputs must raise clear ValueError exceptions."""
    with pytest.raises(ValueError):
        validate_property_input(bad_payload)


def test_artifacts_exist_and_predict_valid_positive_price() -> None:
    """Verify trained artifacts load cleanly and return valid predictions."""
    assert MODEL_PATH.exists(), "Run `python -m src.train` before running inference tests."
    assert METADATA_PATH.exists(), "Metadata JSON missing."

    result = predict_house_price(
        {
            "City": "Mumbai",
            "Location": "Andheri West",
            "Area": 1150,
            "No. of Bedrooms": 2,
            "Resale": 1,
            "CarParking": 1,
            "LiftAvailable": 1,
        }
    )
    assert result["predicted_price_inr"] > 0
    assert result["predicted_price_lakhs"] > 0
    assert result["estimated_price_per_sqft"] > 0
    assert result["model_algorithm"] in {"Gradient Boosting", "Random Forest", "Linear Regression"}
    assert "INR" in result["formatted_price"]


def test_predictor_handles_unseen_location_and_area_increase() -> None:
    """Unseen localities must not crash, and doubling area should increase price."""
    predictor = HousePricePredictor()
    small = predictor.predict(
        {
            "City": "Hyderabad",
            "Location": "Brand New Unseen Layout XYZ",
            "Area": 900,
            "No. of Bedrooms": 2,
        }
    )
    large = predictor.predict(
        {
            "City": "Hyderabad",
            "Location": "Brand New Unseen Layout XYZ",
            "Area": 2400,
            "No. of Bedrooms": 4,
        }
    )
    assert small["predicted_price_inr"] > 0
    assert large["predicted_price_inr"] > small["predicted_price_inr"]
