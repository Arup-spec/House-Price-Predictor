"""Centralized input validation for single and bulk property predictions.

Used across `src/predict.py`, bulk CSV prediction, What-If analysis, and
property comparison tools so invalid values are never silently ignored.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AMENITY_COLUMNS,
    AMENITY_MISSING_SENTINEL,
    CITY_COLUMN,
    LOCATION_COLUMN,
    MAX_AREA_SQFT,
    MAX_BEDROOMS,
    MIN_AREA_SQFT,
    MIN_BEDROOMS,
    SUPPORTED_CITIES,
)

REQUIRED_INPUT_FIELDS = [CITY_COLUMN, LOCATION_COLUMN, "Area", "No. of Bedrooms"]
ALLOWED_AMENITY_VALUES = {0, 1, AMENITY_MISSING_SENTINEL}
_SUPPORTED_CITY_MAP = {c.lower(): c for c in SUPPORTED_CITIES}


def normalize_city(raw_city: Any) -> str:
    """Validate and canonicalize a city name against supported Indian metros."""
    if raw_city is None or (isinstance(raw_city, float) and np.isnan(raw_city)):
        raise ValueError("`City` is required.")
    cleaned = str(raw_city).strip()
    if not cleaned:
        raise ValueError("`City` must be a non-empty string.")
    canonical = _SUPPORTED_CITY_MAP.get(cleaned.lower())
    if canonical is None:
        raise ValueError(
            f"Unsupported City '{cleaned}'. Supported cities are: {', '.join(SUPPORTED_CITIES)}."
        )
    return canonical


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
        If required fields are missing or violate domain bounds.
    """
    if not isinstance(property_details, dict):
        raise TypeError("`property_details` must be a dictionary of property features.")

    missing = [
        field
        for field in REQUIRED_INPUT_FIELDS
        if field not in property_details
        or property_details[field] is None
        or (isinstance(property_details[field], float) and np.isnan(property_details[field]))
    ]
    if missing:
        raise ValueError(f"Missing required property fields: {missing}")

    city = normalize_city(property_details[CITY_COLUMN])
    location = str(property_details[LOCATION_COLUMN]).strip()
    if not location or location.lower() in {"nan", "none"}:
        raise ValueError("`Location` must be a non-empty string.")

    try:
        area = float(property_details["Area"])
    except (TypeError, ValueError) as exc:
        raise ValueError("`Area` must be a positive number (sq. ft.).") from exc
    if not np.isfinite(area) or area <= 0:
        raise ValueError("`Area` must be greater than 0 sq. ft.")
    if area < MIN_AREA_SQFT or area > MAX_AREA_SQFT:
        raise ValueError(
            f"`Area` ({area:,.0f} sq. ft.) must be between {MIN_AREA_SQFT:,.0f} and {MAX_AREA_SQFT:,.0f} sq. ft."
        )

    try:
        bedrooms_val = float(property_details["No. of Bedrooms"])
    except (TypeError, ValueError) as exc:
        raise ValueError("`No. of Bedrooms` must be an integer >= 1.") from exc
    if not np.isfinite(bedrooms_val) or bedrooms_val < MIN_BEDROOMS or bedrooms_val != int(bedrooms_val):
        raise ValueError("`No. of Bedrooms` must be a whole number >= 1.")
    bedrooms = int(bedrooms_val)
    if bedrooms > MAX_BEDROOMS:
        raise ValueError(f"`No. of Bedrooms` ({bedrooms}) cannot exceed {MAX_BEDROOMS}.")

    resale_raw = property_details.get("Resale", 0)
    if resale_raw is None or (isinstance(resale_raw, float) and np.isnan(resale_raw)):
        resale = 0
    else:
        try:
            resale_f = float(resale_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("`Resale` must be 0 (New) or 1 (Resale).") from exc
        if not np.isfinite(resale_f) or resale_f != int(resale_f) or int(resale_f) not in (0, 1):
            raise ValueError("`Resale` must be 0 (New) or 1 (Resale).")
        resale = int(resale_f)

    normalized: Dict[str, Any] = {
        CITY_COLUMN: city,
        LOCATION_COLUMN: location,
        "Area": area,
        "No. of Bedrooms": bedrooms,
        "Resale": resale,
    }

    cols_to_populate = (
        list(expected_columns)
        if expected_columns is not None
        else [CITY_COLUMN, LOCATION_COLUMN, "Area", "No. of Bedrooms", "Resale", *AMENITY_COLUMNS]
    )
    for col in cols_to_populate:
        if col in normalized:
            continue
        if col in AMENITY_COLUMNS:
            raw_val = property_details.get(col, AMENITY_MISSING_SENTINEL)
            if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
                normalized[col] = AMENITY_MISSING_SENTINEL
            else:
                try:
                    val_f = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Amenity '{col}' must be 0 (No), 1 (Yes), or {AMENITY_MISSING_SENTINEL} (Undisclosed)."
                    ) from exc
                if not np.isfinite(val_f) or val_f != int(val_f) or int(val_f) not in ALLOWED_AMENITY_VALUES:
                    raise ValueError(
                        f"Amenity '{col}' got invalid value {raw_val}; expected one of {sorted(ALLOWED_AMENITY_VALUES)}."
                    )
                normalized[col] = int(val_f)

    return normalized


def validate_bulk_dataframe(
    df: pd.DataFrame,
    expected_columns: Iterable[str] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int]]:
    """Validate every row of an uploaded bulk CSV DataFrame without silent drops.

    Returns
    -------
    valid_df : pd.DataFrame
        Normalized valid rows ready for pipeline inference.
    invalid_df : pd.DataFrame
        Original invalid rows annotated with `Row_Number` and `Validation_Error`.
    valid_indices : list[int]
        Original 0-based row indices corresponding to `valid_df`.
    """
    if df.empty:
        raise ValueError("Uploaded CSV file contains no rows.")

    missing_required = [col for col in REQUIRED_INPUT_FIELDS if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {missing_required}. "
            f"Required columns are: {REQUIRED_INPUT_FIELDS}."
        )

    valid_records: List[Dict[str, Any]] = []
    valid_indices: List[int] = []
    invalid_records: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        try:
            normalized = validate_property_input(row_dict, expected_columns=expected_columns)
            valid_records.append(normalized)
            valid_indices.append(int(idx))
        except (ValueError, TypeError) as exc:
            err_row = dict(row_dict)
            err_row["Row_Number"] = int(idx) + 2  # +2 accounts for 1-based indexing + header
            err_row["Validation_Error"] = str(exc)
            invalid_records.append(err_row)

    valid_df = pd.DataFrame(valid_records) if valid_records else pd.DataFrame(columns=list(expected_columns or REQUIRED_INPUT_FIELDS))
    invalid_df = pd.DataFrame(invalid_records)
    return valid_df, invalid_df, valid_indices
