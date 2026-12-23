"""Unit tests for model loading, prediction, bulk CSV, history DB, SHAP & PDF."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pandas as pd
import pytest

from src.config import BEST_MODEL_PATH, METADATA_PATH, MODEL_PATH, PREPROCESSOR_PATH
from src.explainability import compute_global_shap_summary, explain_single_prediction
from src.predict import HousePricePredictor, predict_house_price
from src.report_generator import generate_valuation_pdf_bytes
from src.storage import (
    clear_session_history,
    delete_prediction,
    get_aggregate_usage_stats,
    get_session_history,
    save_prediction,
)


def test_required_dependencies_installed() -> None:
    """Verify key runtime dependencies are present and importable."""
    for pkg in ("pandas", "numpy", "scikit-learn", "streamlit", "plotly", "shap", "fpdf2", "xgboost"):
        ver = importlib.metadata.version(pkg)
        assert ver


def test_artifacts_exist_and_predict_valid_positive_price() -> None:
    """Verify saved artifacts load cleanly and return enriched valuation output."""
    assert MODEL_PATH.exists()
    assert BEST_MODEL_PATH.exists()
    assert PREPROCESSOR_PATH.exists()
    assert METADATA_PATH.exists()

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
    assert result["prediction_interval"]["low_inr"] <= result["predicted_price_inr"]
    assert result["prediction_interval"]["high_inr"] >= result["predicted_price_inr"]
    assert "INR" in result["formatted_price"]


def test_unseen_locality_and_what_if_consistency() -> None:
    """Unseen localities must fall back safely, and larger area must raise estimate."""
    predictor = HousePricePredictor()
    wi = predictor.predict_what_if(
        {"City": "Hyderabad", "Location": "Unseen Layout Alpha", "Area": 900, "No. of Bedrooms": 2},
        {"City": "Hyderabad", "Location": "Unseen Layout Alpha", "Area": 2400, "No. of Bedrooms": 4},
    )
    assert wi["baseline"]["reliability_tier"] == "Unseen Locality (City Fallback)"
    assert wi["modified"]["predicted_price_inr"] > wi["baseline"]["predicted_price_inr"]
    assert wi["pct_diff"] > 0


def test_shap_local_and_global_explanations() -> None:
    """Verify real SHAP local and global attributions run on the saved model."""
    predictor = HousePricePredictor()
    res = predictor.predict(
        {"City": "Bangalore", "Location": "Whitefield", "Area": 1450, "No. of Bedrooms": 3}
    )
    local_exp = explain_single_prediction(predictor.pipeline, res["input_df"], top_n=8)
    assert local_exp["supported"] is True
    assert not local_exp["contributions"].empty
    assert len(local_exp["narrative"]) >= 1

    sample_df = pd.DataFrame([res["validated_input"]] * 10)
    global_exp = compute_global_shap_summary(predictor.pipeline, sample_df, max_samples=10)
    assert global_exp["supported"] is True
    assert not global_exp["summary_df"].empty


def test_pdf_report_generation_returns_valid_pdf() -> None:
    """Verify fpdf2 produces a non-empty valid PDF header."""
    predictor = HousePricePredictor()
    res = predictor.predict(
        {"City": "Chennai", "Location": "Adyar", "Area": 1300, "No. of Bedrooms": 3}
    )
    shap_exp = explain_single_prediction(predictor.pipeline, res["input_df"], top_n=5)
    pdf_bytes = generate_valuation_pdf_bytes(res, predictor.metadata, shap_exp)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_bulk_csv_prediction_keeps_invalid_rows_visible() -> None:
    """Bulk predictions must score valid rows and report invalid rows with reasons."""
    predictor = HousePricePredictor()
    upload_df = pd.DataFrame(
        [
            {"City": "Mumbai", "Location": "Andheri West", "Area": 1150, "No. of Bedrooms": 2},
            {"City": "Atlantis", "Location": "Center", "Area": 1200, "No. of Bedrooms": 2},
            {"City": "Kolkata", "Location": "New Town", "Area": -100, "No. of Bedrooms": 2},
        ]
    )
    results_df, invalid_df, summary = predictor.predict_bulk_dataframe(upload_df)
    assert summary["total_rows"] == 3
    assert summary["valid_rows"] == 1
    assert summary["invalid_rows"] == 2
    assert len(results_df) == 1
    assert len(invalid_df) == 2
    assert "Validation_Error" in invalid_df.columns


def test_sqlite_history_is_session_isolated(tmp_path: Path) -> None:
    """Session A must never see or delete Session B's SQLite prediction history."""
    db_file = tmp_path / "test_estateiq.db"
    predictor = HousePricePredictor()
    res = predictor.predict({"City": "Delhi", "Location": "Saket", "Area": 1500, "No. of Bedrooms": 3})

    rec_a = save_prediction("sess-a", res, db_path=db_file)
    rec_b = save_prediction("sess-b", res, db_path=db_file)

    hist_a = get_session_history("sess-a", db_path=db_file)
    hist_b = get_session_history("sess-b", db_path=db_file)
    assert len(hist_a) == 1 and int(hist_a.iloc[0]["id"]) == rec_a
    assert len(hist_b) == 1 and int(hist_b.iloc[0]["id"]) == rec_b

    # Attempt cross-session delete must affect 0 rows
    assert delete_prediction(rec_b, "sess-a", db_path=db_file) == 0
    assert len(get_session_history("sess-b", db_path=db_file)) == 1

    agg = get_aggregate_usage_stats(db_path=db_file)
    assert agg["total_predictions"] == 2
    assert agg["unique_sessions"] == 2

    clear_session_history("sess-a", db_path=db_file)
    assert get_session_history("sess-a", db_path=db_file).empty
    assert len(get_session_history("sess-b", db_path=db_file)) == 1
