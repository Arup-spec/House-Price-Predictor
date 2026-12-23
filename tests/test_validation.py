"""Unit tests for strict input and bulk CSV validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import AMENITY_MISSING_SENTINEL
from src.validation import validate_bulk_dataframe, validate_property_input


def test_validate_property_input_normalizes_city_and_defaults_amenities() -> None:
    """Case-insensitive city names normalize cleanly and omitted amenities default to 9."""
    validated = validate_property_input(
        {
            "City": " bangalore ",
            "Location": "Whitefield",
            "Area": 1350,
            "No. of Bedrooms": 3,
        }
    )
    assert validated["City"] == "Bangalore"
    assert validated["Resale"] == 0
    assert validated["CarParking"] == AMENITY_MISSING_SENTINEL


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"Location": "Whitefield", "Area": 1200, "No. of Bedrooms": 2},
        {"City": "", "Location": "Whitefield", "Area": 1200, "No. of Bedrooms": 2},
        {"City": "Goa", "Location": "Panjim", "Area": 1200, "No. of Bedrooms": 2},
        {"City": "Delhi", "Location": "Saket", "Area": -500, "No. of Bedrooms": 2},
        {"City": "Delhi", "Location": "Saket", "Area": 50, "No. of Bedrooms": 2},
        {"City": "Delhi", "Location": "Saket", "Area": 999999, "No. of Bedrooms": 2},
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 0},
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2.5},
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 20},
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "Resale": 2},
        {"City": "Delhi", "Location": "Saket", "Area": 1200, "No. of Bedrooms": 2, "CarParking": 5},
    ],
)
def test_validate_property_input_rejects_invalid_values(bad_payload: dict) -> None:
    """Invalid inputs must raise descriptive ValueError exceptions."""
    with pytest.raises(ValueError):
        validate_property_input(bad_payload)


def test_validate_bulk_dataframe_missing_required_columns_raises() -> None:
    """Bulk CSV missing mandatory columns must raise ValueError immediately."""
    bad_df = pd.DataFrame([{"City": "Mumbai", "Area": 1000}])
    with pytest.raises(ValueError):
        validate_bulk_dataframe(bad_df)
