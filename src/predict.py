"""Reusable inference and artifact-loading module for House Price Prediction.

This module is strictly decoupled from model training (`src/train.py`) and
UI presentation (`app.py`). Both CLI callers, unit tests, and Streamlit import
from here without triggering retraining or duplicating preprocessing logic.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    CITY_COLUMN,
    LOCATION_COLUMN,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
)
from src.data_utils import format_inr
from src.preprocessing import get_expected_input_columns

REQUIRED_INPUT_FIELDS = [CITY_COLUMN, LOCATION_COLUMN, "Area", "No. of Bedrooms"]
ALLOWED_AMENITY_VALUES = {0, 1, AMENITY_MISSING_SENTINEL}


@lru_cache(maxsize=2)
def load_trained_model(model_path: str = str(MODEL_PATH)) -> Any:
    """Load and cache the persisted scikit-learn Pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run `python -m src.train` first."
        )
    return joblib.load(path)


@lru_cache(maxsize=2)
def load_metadata(metadata_path: str = str(METADATA_PATH)) -> Dict[str, Any]:
    """Load and cache model metadata JSON."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at '{path}'. Run `python -m src.train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_comparison_results(comparison_path: Path = MODEL_COMPARISON_PATH) -> pd.DataFrame:
    """Load the saved model comparison table for reporting or dashboards."""
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison report not found at '{comparison_path}'. "
            "Run `python -m src.train` first."
        )
    return pd.read_csv(comparison_path)


def validate_property_input(
    property_details: Dict[str, Any],
    expected_columns: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Validate and normalize a single property input dictionary.

    Raises
    ------
    TypeError
        If `property_details` is not a dictionary.
    ValueError
        If required fields are missing or contain invalid values.
    """
    if not isinstance(property_details, dict):
        raise TypeError("`property_details` must be a dictionary of property features.")

    missing = [
        field
        for field in REQUIRED_INPUT_FIELDS
        if field not in property_details or property_details[field] is None
    ]
    if missing:
        raise ValueError(f"Missing required property fields: {missing}")

    city = str(property_details[CITY_COLUMN]).strip()
    location = str(property_details[LOCATION_COLUMN]).strip()
    if not city:
        raise ValueError("`City` must be a non-empty string.")
    if not location:
        raise ValueError("`Location` must be a non-empty string.")

    try:
        area = float(property_details["Area"])
    except (TypeError, ValueError) as exc:
        raise ValueError("`Area` must be a positive number (sq. ft.).") from exc
    if not np.isfinite(area) or area <= 0:
        raise ValueError("`Area` must be greater than 0 sq. ft.")

    try:
        bedrooms_val = float(property_details["No. of Bedrooms"])
    except (TypeError, ValueError) as exc:
        raise ValueError("`No. of Bedrooms` must be an integer >= 1.") from exc
    if not np.isfinite(bedrooms_val) or bedrooms_val < 1 or bedrooms_val != int(bedrooms_val):
        raise ValueError("`No. of Bedrooms` must be a whole number >= 1.")
    bedrooms = int(bedrooms_val)

    resale_raw = property_details.get("Resale", 0)
    if resale_raw is None:
        resale = 0
    else:
        try:
            resale = int(resale_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("`Resale` must be 0 (New) or 1 (Resale).") from exc
        if resale not in (0, 1):
            raise ValueError("`Resale` must be 0 (New) or 1 (Resale).")

    normalized: Dict[str, Any] = {
        CITY_COLUMN: city,
        LOCATION_COLUMN: location,
        "Area": area,
        "No. of Bedrooms": bedrooms,
        "Resale": resale,
    }

    # Normalize optional amenity fields; omitted/None fields default to sentinel `9`
    # so the preprocessing pipeline treats them accurately as undisclosed (`NaN`).
    cols_to_populate = list(expected_columns) if expected_columns is not None else get_expected_input_columns()
    for col in cols_to_populate:
        if col in normalized:
            continue
        if col in AMENITY_COLUMNS:
            raw_val = property_details.get(col, AMENITY_MISSING_SENTINEL)
            if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
                normalized[col] = AMENITY_MISSING_SENTINEL
            else:
                try:
                    val = int(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Amenity '{col}' must be 0 (No), 1 (Yes), or {AMENITY_MISSING_SENTINEL} (Undisclosed)."
                    ) from exc
                if val not in ALLOWED_AMENITY_VALUES:
                    raise ValueError(
                        f"Amenity '{col}' got invalid value {val}; expected one of {sorted(ALLOWED_AMENITY_VALUES)}."
                    )
                normalized[col] = val

    return normalized


class HousePricePredictor:
    """Reusable predictor wrapping the saved scikit-learn pipeline and metadata."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline = load_trained_model(str(model_path))
        self.metadata = load_metadata(str(metadata_path))

    @property
    def input_features(self) -> List[str]:
        """Return ordered input feature names recorded in metadata."""
        return list(self.metadata.get("input_features", get_expected_input_columns()))

    def predict(self, property_details: Dict[str, Any]) -> Dict[str, Any]:
        """Validate property details, run the saved pipeline, and return price estimate."""
        validated = validate_property_input(property_details, expected_columns=self.input_features)
        input_df = pd.DataFrame([validated], columns=self.input_features)

        predicted_inr = float(self.pipeline.predict(input_df)[0])
        predicted_inr = max(predicted_inr, 0.0)
        area = float(validated["Area"])

        return {
            "predicted_price_inr": round(predicted_inr, 2),
            "predicted_price_lakhs": round(predicted_inr / 1e5, 2),
            "formatted_price": format_inr(predicted_inr),
            "estimated_price_per_sqft": round(predicted_inr / area, 2),
            "model_algorithm": self.metadata.get("selected_algorithm", "Unknown"),
            "validated_input": validated,
        }


def predict_house_price(
    property_details: Dict[str, Any],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> Dict[str, Any]:
    """Convenience wrapper returning full prediction details for one property."""
    predictor = HousePricePredictor(model_path=model_path, metadata_path=metadata_path)
    return predictor.predict(property_details)


def main() -> None:
    """Run sample predictions from the command line to verify end-to-end inference."""
    samples = [
        {
            "City": "Mumbai",
            "Location": "Andheri West",
            "Area": 1150,
            "No. of Bedrooms": 2,
            "Resale": 1,
            "CarParking": 1,
            "LiftAvailable": 1,
            "24X7Security": 1,
            "Gymnasium": 1,
        },
        {
            "City": "Bangalore",
            "Location": "Whitefield",
            "Area": 1450,
            "No. of Bedrooms": 3,
            "Resale": 0,
            "CarParking": 1,
            "PowerBackup": 1,
            "SwimmingPool": 1,
        },
        {
            "City": "Kolkata",
            "Location": "New Town",
            "Area": 1050,
            "No. of Bedrooms": 2,
            "Resale": 0,
        },
    ]

    predictor = HousePricePredictor()
    print("=" * 72)
    print(f"SAMPLE PREDICTIONS USING SAVED MODEL ({predictor.metadata['selected_algorithm']})")
    print("=" * 72)
    for sample in samples:
        result = predictor.predict(sample)
        print(
            f"{sample['City']} - {sample['Location']} | "
            f"{sample['Area']} sqft, {sample['No. of Bedrooms']} BHK -> "
            f"{result['formatted_price']} "
            f"(INR {result['predicted_price_inr']:,.0f}, "
            f"~INR {result['estimated_price_per_sqft']:,.0f}/sqft)"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
