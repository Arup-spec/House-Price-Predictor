"""Explainable AI (SHAP) module for EstateIQ.

Generates strictly model-derived local (single-property) and global (dataset)
feature attributions using `shap.TreeExplainer` (or linear coefficient fallback).
Never invents explanations.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap


def _get_feature_names(preprocessor: Any) -> List[str]:
    return [str(name) for name in preprocessor.named_steps["column_transformer"].get_feature_names_out()]


def _unwrap_estimator(pipeline: Any) -> Any:
    model_step = pipeline.named_steps["model"]
    return getattr(model_step, "regressor_", model_step)


def _humanize_feature_name(raw_name: str) -> str:
    mapping = {
        "Area": "Total Area (sq. ft.)",
        "LogArea": "Log(Area) Scaling",
        "No. of Bedrooms": "Bedrooms (BHK)",
        "AreaPerBedroom": "Space per Bedroom",
        "BedroomDensity": "Bedroom Density",
        "TotalAmenities": "Disclosed Amenity Count",
        "AmenityRatio": "Amenity Completeness Ratio",
        "FurnishingScore": "Furnishing Proxy Score",
        "AmenitiesDisclosed": "Amenities Disclosed Flag",
        "Resale": "Resale vs. New Sale",
        "CityLocation": "City & Micro-Locality Price Tier",
        "CarParking": "Car Parking",
        "LiftAvailable": "Lift Available",
        "PowerBackup": "Power Backup",
        "24X7Security": "24x7 Security",
        "Gymnasium": "Gymnasium",
        "SwimmingPool": "Swimming Pool",
        "ClubHouse": "Club House",
        "Gasconnection": "Piped Gas Connection",
    }
    if raw_name in mapping:
        return mapping[raw_name]
    if raw_name.startswith("City_"):
        return f"City: {raw_name.replace('City_', '')}"
    return raw_name


def explain_single_prediction(
    pipeline: Any,
    input_df: pd.DataFrame,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute real SHAP contributions for a single validated property row."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = _unwrap_estimator(pipeline)
    feature_names = _get_feature_names(preprocessor)
    X_tx = np.asarray(preprocessor.transform(input_df), dtype=float)

    model_step = pipeline.named_steps["model"]
    is_log_target = hasattr(model_step, "regressor_")

    try:
        if hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float).ravel()
            shap_vals = coef * X_tx[0]
            base_val = float(getattr(estimator, "intercept_", 0.0))
            explainer_type = "Linear Coefficient Attribution"
        else:
            explainer = shap.TreeExplainer(estimator)
            sv = explainer.shap_values(X_tx)
            shap_vals = np.asarray(sv, dtype=float)[0]
            base_val = float(np.asarray(explainer.expected_value).ravel()[0])
            explainer_type = f"SHAP TreeExplainer ({type(estimator).__name__})"
    except Exception as exc:
        return {
            "supported": False,
            "reason": f"SHAP explanation unavailable for {type(estimator).__name__}: {exc}",
            "contributions": pd.DataFrame(),
            "narrative": [],
        }

    # Group raw transformed feature names cleanly and build contribution table
    rows = []
    for fname, sval in zip(feature_names, shap_vals):
        impact_pct = (np.expm1(sval) * 100.0) if is_log_target else None
        rows.append(
            {
                "Feature": fname,
                "Feature_Label": _humanize_feature_name(fname),
                "SHAP_Value": float(sval),
                "Abs_SHAP": abs(float(sval)),
                "Approx_Impact_Pct": round(float(impact_pct), 1) if impact_pct is not None else None,
                "Direction": "Increases Estimate" if sval > 0 else ("Decreases Estimate" if sval < 0 else "Neutral"),
            }
        )

    contrib_df = (
        pd.DataFrame(rows)
        .sort_values("Abs_SHAP", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    narrative: List[str] = []
    for _, row in contrib_df.head(5).iterrows():
        if abs(row["SHAP_Value"]) < 1e-4:
            continue
        verb = "increased" if row["SHAP_Value"] > 0 else "decreased"
        if row["Approx_Impact_Pct"] is not None:
            narrative.append(
                f"{row['Feature_Label']} {verb} the estimated price ({row['Approx_Impact_Pct']:+.1f}% log-space contribution)."
            )
        else:
            narrative.append(
                f"{row['Feature_Label']} {verb} the estimated price by INR {row['SHAP_Value']:+,.0f}."
            )

    return {
        "supported": True,
        "explainer_type": explainer_type,
        "is_log_target": is_log_target,
        "base_value": base_val,
        "contributions": contrib_df,
        "narrative": narrative,
    }


def compute_global_shap_summary(
    pipeline: Any,
    sample_df: pd.DataFrame,
    max_samples: int = 250,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute real global mean(|SHAP|) across a dataset sample."""
    if len(sample_df) > max_samples:
        sample_df = sample_df.sample(n=max_samples, random_state=random_state)

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = _unwrap_estimator(pipeline)
    feature_names = _get_feature_names(preprocessor)
    X_tx = np.asarray(preprocessor.transform(sample_df), dtype=float)

    try:
        if hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float).ravel()
            sv_matrix = X_tx * coef
            explainer_type = "Linear Global Attribution"
        else:
            explainer = shap.TreeExplainer(estimator)
            sv_matrix = np.asarray(explainer.shap_values(X_tx), dtype=float)
            explainer_type = f"SHAP TreeExplainer ({type(estimator).__name__})"
    except Exception as exc:
        return {"supported": False, "reason": str(exc), "summary_df": pd.DataFrame()}

    mean_abs = np.abs(sv_matrix).mean(axis=0)
    summary_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Feature_Label": [_humanize_feature_name(f) for f in feature_names],
                "Mean_Abs_SHAP": np.round(mean_abs, 5),
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "supported": True,
        "explainer_type": explainer_type,
        "sample_size": len(sample_df),
        "summary_df": summary_df,
        "shap_matrix": sv_matrix,
        "feature_matrix": X_tx,
        "feature_names": feature_names,
    }
