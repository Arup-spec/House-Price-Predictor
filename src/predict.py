"""Reusable inference, bulk prediction, uncertainty & comparison module for EstateIQ.

Strictly decoupled from model training (`src/train.py`) and UI presentation.
Uses `src.validation` for input checks and `artifacts/metadata.json` for
empirical out-of-fold uncertainty intervals and locality coverage indicators.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    CITY_COLUMN,
    CITY_WISE_METRICS_PATH,
    LOCATION_COLUMN,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
)
from src.data_utils import format_inr
from src.preprocessing import compute_furnishing_proxy_label, get_expected_input_columns
from src.validation import validate_bulk_dataframe, validate_property_input


def _resolve_model_path(model_path: Path | None = None) -> Path:
    if model_path is not None:
        return model_path
    if BEST_MODEL_PATH.exists():
        return BEST_MODEL_PATH
    return MODEL_PATH


@lru_cache(maxsize=4)
def load_trained_model(model_path: str | None = None) -> Any:
    """Load and cache the persisted scikit-learn Pipeline from disk."""
    path = _resolve_model_path(Path(model_path) if model_path else None)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run `python -m src.train` first."
        )
    return joblib.load(path)


@lru_cache(maxsize=4)
def load_metadata(metadata_path: str = str(METADATA_PATH)) -> Dict[str, Any]:
    """Load and cache model metadata JSON."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at '{path}'. Run `python -m src.train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_comparison_results(comparison_path: Path = MODEL_COMPARISON_PATH) -> pd.DataFrame:
    """Load saved model comparison metrics CSV."""
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison report not found at '{comparison_path}'. Run `python -m src.train` first."
        )
    return pd.read_csv(comparison_path)


def load_city_wise_results(city_metrics_path: Path = CITY_WISE_METRICS_PATH) -> pd.DataFrame:
    """Load saved city-wise evaluation metrics CSV."""
    if not city_metrics_path.exists():
        raise FileNotFoundError(
            f"City-wise metrics report not found at '{city_metrics_path}'. Run `python -m src.train` first."
        )
    return pd.read_csv(city_metrics_path)


class HousePricePredictor:
    """Reusable predictor wrapping the saved scikit-learn pipeline and metadata."""

    def __init__(
        self,
        model_path: Path | None = None,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.model_path = _resolve_model_path(model_path)
        self.metadata_path = metadata_path
        self.pipeline = load_trained_model(str(self.model_path))
        self.metadata = load_metadata(str(metadata_path))

    @property
    def input_features(self) -> List[str]:
        """Return ordered input feature names recorded in metadata."""
        return list(self.metadata.get("input_features", get_expected_input_columns()))

    def _compute_reliability_and_interval(
        self,
        city: str,
        location: str,
        predicted_inr: float,
    ) -> Tuple[str, str, Dict[str, Any] | None]:
        """Derive honest reliability tier and 80% empirical OOF interval."""
        loc_counts = self.metadata.get("train_location_counts", {})
        loc_key = f"{city} - {location}"
        n_train = int(loc_counts.get(loc_key, 0))

        if n_train >= 20:
            tier = "High Locality Coverage"
            note = f"Seen {n_train} times in training data for {city}."
        elif n_train >= 3:
            tier = "Moderate Locality Coverage"
            note = f"Seen {n_train} times in training data; shrunk toward {city} baseline."
        elif n_train >= 1:
            tier = "Low Locality Coverage"
            note = f"Only {n_train} training example(s); relies heavily on smoothed {city} pricing."
        else:
            tier = "Unseen Locality (City Fallback)"
            note = f"'{location}' was not seen in training for {city}; estimate uses smoothed city priors."

        quantiles = self.metadata.get("uncertainty_quantiles") or {}
        by_city = quantiles.get("by_city", {})
        bounds = by_city.get(city) or quantiles.get("overall")
        if not bounds:
            return tier, note, None

        low_inr = max(0.0, predicted_inr * float(bounds["low_multiplier"]))
        high_inr = max(low_inr, predicted_inr * float(bounds["high_multiplier"]))
        interval = {
            "low_inr": round(low_inr, 2),
            "high_inr": round(high_inr, 2),
            "low_formatted": format_inr(low_inr),
            "high_formatted": format_inr(high_inr),
            "method": quantiles.get("method", "Empirical 80% OOF residual interval"),
        }
        return tier, note, interval

    def predict(self, property_details: Dict[str, Any]) -> Dict[str, Any]:
        """Validate property details, predict price, and return enriched valuation."""
        validated = validate_property_input(property_details, expected_columns=self.input_features)
        input_df = pd.DataFrame([validated], columns=self.input_features)

        predicted_inr = max(float(self.pipeline.predict(input_df)[0]), 0.0)
        area = float(validated["Area"])
        tier, reliability_note, interval = self._compute_reliability_and_interval(
            validated[CITY_COLUMN], validated[LOCATION_COLUMN], predicted_inr
        )

        return {
            "predicted_price_inr": round(predicted_inr, 2),
            "predicted_price_lakhs": round(predicted_inr / 1e5, 2),
            "formatted_price": format_inr(predicted_inr),
            "estimated_price_per_sqft": round(predicted_inr / area, 2),
            "model_algorithm": self.metadata.get("selected_algorithm", "Unknown"),
            "model_version": self.metadata.get("model_version", "2.0.0"),
            "reliability_tier": tier,
            "reliability_note": reliability_note,
            "prediction_interval": interval,
            "furnishing_proxy": compute_furnishing_proxy_label(validated),
            "validated_input": validated,
            "input_df": input_df,
        }

    def predict_what_if(
        self,
        baseline_details: Dict[str, Any],
        modified_details: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compare baseline and modified property estimates using identical pipeline."""
        base_res = self.predict(baseline_details)
        mod_res = self.predict(modified_details)

        abs_diff = mod_res["predicted_price_inr"] - base_res["predicted_price_inr"]
        pct_diff = (
            (abs_diff / base_res["predicted_price_inr"]) * 100.0
            if base_res["predicted_price_inr"] > 0
            else 0.0
        )
        return {
            "baseline": base_res,
            "modified": mod_res,
            "abs_diff_inr": round(abs_diff, 2),
            "abs_diff_lakhs": round(abs_diff / 1e5, 2),
            "pct_diff": round(pct_diff, 2),
        }

    def predict_bulk_dataframe(
        self,
        df: pd.DataFrame,
        chunk_size: int = 500,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Validate uploaded CSV rows and batch-predict all valid rows."""
        valid_df, invalid_df, valid_indices = validate_bulk_dataframe(
            df, expected_columns=self.input_features
        )

        if valid_df.empty:
            return (
                pd.DataFrame(),
                invalid_df,
                {"total_rows": len(df), "valid_rows": 0, "invalid_rows": len(invalid_df)},
            )

        ordered_df = valid_df[self.input_features]
        preds: List[float] = []
        n_total = len(ordered_df)
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            batch_preds = np.maximum(self.pipeline.predict(ordered_df.iloc[start:end]), 0.0)
            preds.extend([float(x) for x in batch_preds])
            if progress_callback is not None:
                progress_callback(end / n_total)

        results_df = valid_df[[CITY_COLUMN, LOCATION_COLUMN, "Area", "No. of Bedrooms", "Resale"]].copy()
        results_df.insert(0, "Source_Row", [idx + 2 for idx in valid_indices])
        results_df["Predicted_Price_INR"] = np.round(preds, 2)
        results_df["Predicted_Price_Lakhs"] = np.round(np.array(preds) / 1e5, 2)
        results_df["Formatted_Price"] = [format_inr(p) for p in preds]
        results_df["Est_Price_Per_SqFt"] = np.round(
            results_df["Predicted_Price_INR"] / results_df["Area"], 2
        )

        summary = {
            "total_rows": len(df),
            "valid_rows": len(results_df),
            "invalid_rows": len(invalid_df),
            "median_predicted_lakhs": round(float(results_df["Predicted_Price_Lakhs"].median()), 2),
        }
        return results_df, invalid_df, summary


def predict_house_price(
    property_details: Dict[str, Any],
    model_path: Path | None = None,
    metadata_path: Path = METADATA_PATH,
) -> Dict[str, Any]:
    """Convenience wrapper returning enriched prediction details for one property."""
    predictor = HousePricePredictor(model_path=model_path, metadata_path=metadata_path)
    return predictor.predict(property_details)


def main() -> None:
    """Run sample CLI predictions to verify end-to-end inference."""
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
    print("=" * 76)
    print(f"ESTATEIQ PREDICTIONS ({predictor.metadata['selected_algorithm']})")
    print("=" * 76)
    for sample in samples:
        res = predictor.predict(sample)
        interval = res.get("prediction_interval") or {}
        rng = f"[{interval.get('low_formatted', '?')} - {interval.get('high_formatted', '?')}]"
        print(
            f"{sample['City']} - {sample['Location']} | {sample['Area']} sqft, {sample['No. of Bedrooms']} BHK -> "
            f"{res['formatted_price']} ({res['reliability_tier']}) | 80% Hist. Interval: {rng}"
        )
    print("=" * 76)


if __name__ == "__main__":
    main()
