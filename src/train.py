"""Model training, tuning, nested CV, city-wise evaluation & artifact persistence.

Trains and objectively compares 5 models on identical leak-free splits:
1. Linear Regression (OHE baseline)
2. Random Forest Regressor (TargetEncoder + log1p target + RandomizedSearchCV)
3. Gradient Boosting Regressor (TargetEncoder + log1p target + RandomizedSearchCV)
4. HistGradientBoosting Regressor (TargetEncoder + log1p target + RandomizedSearchCV)
5. XGBoost Regressor (TargetEncoder + log1p target + RandomizedSearchCV)

Also computes:
- Unbiased Nested Cross-Validation (outer 3-fold x inner 3-fold) for top boosters.
- Out-of-fold empirical residual quantiles (`[p10, p90]` in log-price space)
  per city and overall for honest prediction uncertainty intervals.
- City-wise test metrics saved to `reports/city_wise_metrics.csv`.
- Persists `models/best_model.joblib`, `models/preprocessing_pipeline.joblib`,
  `artifacts/best_model.joblib`, and `artifacts/metadata.json`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_PATH,
    CITY_COLUMN,
    CITY_WISE_METRICS_PATH,
    CV_FOLDS,
    DATASET_PATH,
    METADATA_PATH,
    MIN_LOCATION_FREQUENCY,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PPS_MAX_THRESHOLD,
    PPS_MIN_THRESHOLD,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_utils import load_dataset
from src.evaluate import (
    compute_city_wise_metrics,
    compute_regression_metrics,
    extract_feature_importance,
    generate_evaluation_visualizations,
    save_comparison_table,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    clean_base_dataset,
    filter_training_price_errors,
    get_expected_input_columns,
    split_dataset,
)


def build_model_pipeline(
    regressor: Any,
    feature_columns: List[str],
    use_log_target: bool,
    location_encoding: str = "target",
) -> Pipeline:
    """Wrap leak-free preprocessing + regressor (with optional log1p target)."""
    preprocessor = build_preprocessing_pipeline(
        available_columns=feature_columns,
        min_location_frequency=MIN_LOCATION_FREQUENCY,
        location_encoding="target" if location_encoding == "target" else "ohe",
    )
    model_step = (
        TransformedTargetRegressor(
            regressor=regressor,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        if use_log_target
        else regressor
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model_step)])


def tune_and_build_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[Dict[str, Tuple[Pipeline, Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    """Build baseline LinearRegression, tune 4 tree/boosting models, and run Nested CV."""
    feature_cols = list(X_train.columns)
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Baseline: Linear Regression (OHE, raw target avoids expm1 blow-up)
    lr_pipeline = build_model_pipeline(
        LinearRegression(), feature_cols, use_log_target=False, location_encoding="ohe"
    )

    # 2. Random Forest Regressor
    print("Tuning RandomForestRegressor...")
    rf_base = build_model_pipeline(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        feature_cols,
        use_log_target=True,
    )
    rf_search = RandomizedSearchCV(
        estimator=rf_base,
        param_distributions={
            "model__regressor__n_estimators": [180, 240],
            "model__regressor__max_depth": [16, 22, 28],
            "model__regressor__min_samples_leaf": [3, 5, 8],
            "model__regressor__max_features": ["sqrt", 0.4, 0.7],
        },
        n_iter=6,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    rf_params = {k.replace("model__regressor__", ""): v for k, v in rf_search.best_params_.items()}
    print(f"  Best RF params: {rf_params}")

    # 3. Gradient Boosting Regressor
    print("Tuning GradientBoostingRegressor...")
    gbr_base = build_model_pipeline(
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        feature_cols,
        use_log_target=True,
    )
    gbr_search = RandomizedSearchCV(
        estimator=gbr_base,
        param_distributions={
            "model__regressor__n_estimators": [200, 280],
            "model__regressor__learning_rate": [0.05, 0.08],
            "model__regressor__max_depth": [4, 5],
            "model__regressor__min_samples_leaf": [5, 10],
            "model__regressor__subsample": [0.85, 0.95],
            "model__regressor__max_features": [0.5, 0.8],
        },
        n_iter=5,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    gbr_search.fit(X_train, y_train)
    gbr_params = {k.replace("model__regressor__", ""): v for k, v in gbr_search.best_params_.items()}
    print(f"  Best GBR params: {gbr_params}")

    # 4. HistGradientBoosting Regressor
    print("Tuning HistGradientBoostingRegressor...")
    hgbr_base = build_model_pipeline(
        HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        feature_cols,
        use_log_target=True,
    )
    hgbr_search = RandomizedSearchCV(
        estimator=hgbr_base,
        param_distributions={
            "model__regressor__max_iter": [250, 350, 450],
            "model__regressor__learning_rate": [0.03, 0.05, 0.08],
            "model__regressor__max_leaf_nodes": [31, 63, 95],
            "model__regressor__min_samples_leaf": [10, 20, 30],
            "model__regressor__l2_regularization": [0.1, 1.0, 5.0],
        },
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    hgbr_search.fit(X_train, y_train)
    hgbr_params = {k.replace("model__regressor__", ""): v for k, v in hgbr_search.best_params_.items()}
    print(f"  Best HistGBR params: {hgbr_params}")

    # 5. XGBoost Regressor
    print("Tuning XGBRegressor...")
    xgb_base = build_model_pipeline(
        XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist"),
        feature_cols,
        use_log_target=True,
    )
    xgb_search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions={
            "model__regressor__n_estimators": [250, 350, 450],
            "model__regressor__learning_rate": [0.03, 0.05, 0.08],
            "model__regressor__max_depth": [5, 6, 7],
            "model__regressor__min_child_weight": [3, 6, 10],
            "model__regressor__subsample": [0.8, 0.9],
            "model__regressor__colsample_bytree": [0.7, 0.85],
            "model__regressor__reg_lambda": [1.0, 3.0, 8.0],
        },
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    xgb_search.fit(X_train, y_train)
    xgb_params = {k.replace("model__regressor__", ""): v for k, v in xgb_search.best_params_.items()}
    print(f"  Best XGBoost params: {xgb_params}")

    # Genuine Nested CV (outer 3-fold x inner 3-fold) for fast top boosters
    nested_cv_results: Dict[str, Dict[str, float]] = {}
    outer_nested = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for n_name, n_search in [
        ("XGBoost", xgb_search),
        ("HistGradientBoosting", hgbr_search),
    ]:
        print(f"Running Nested Cross-Validation for {n_name} (3 outer x 3 inner folds)...")
        scores = cross_validate(
            n_search,
            X_train,
            y_train,
            cv=outer_nested,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        nested_cv_results[n_name] = {
            "nested_cv_rmse_lakhs": round(float((-scores["test_rmse"] / 1e5).mean()), 2),
            "nested_cv_mae_lakhs": round(float((-scores["test_mae"] / 1e5).mean()), 2),
            "nested_cv_r2": round(float(scores["test_r2"].mean()), 4),
        }

    models = {
        "Linear Regression": (lr_pipeline, {"encoding": "ohe", "target_transform": "none"}),
        "Random Forest": (rf_search.best_estimator_, {"encoding": "target", "target_transform": "log1p", **rf_params}),
        "Gradient Boosting": (gbr_search.best_estimator_, {"encoding": "target", "target_transform": "log1p", **gbr_params}),
        "HistGradientBoosting": (hgbr_search.best_estimator_, {"encoding": "target", "target_transform": "log1p", **hgbr_params}),
        "XGBoost": (xgb_search.best_estimator_, {"encoding": "target", "target_transform": "log1p", **xgb_params}),
    }
    return models, nested_cv_results


def compute_oof_uncertainty_quantiles(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> Dict[str, Any]:
    """Compute empirical 80% out-of-fold log-residual intervals per city & overall."""
    oof_preds = cross_val_predict(best_pipeline, X_train, y_train, cv=cv, n_jobs=1)
    log_residuals = np.log1p(np.maximum(y_train.values, 1.0)) - np.log1p(np.maximum(oof_preds, 1.0))

    overall_q10, overall_q90 = np.quantile(log_residuals, [0.10, 0.90])
    by_city: Dict[str, Dict[str, float]] = {}
    for city in sorted(X_train[CITY_COLUMN].unique()):
        mask = (X_train[CITY_COLUMN] == city).values
        q10, q90 = np.quantile(log_residuals[mask], [0.10, 0.90])
        by_city[city] = {
            "low_multiplier": round(float(np.exp(q10)), 4),
            "high_multiplier": round(float(np.exp(q90)), 4),
        }

    return {
        "method": "Empirical 80% out-of-fold log-residual quantiles (10th-90th pct)",
        "overall": {
            "low_multiplier": round(float(np.exp(overall_q10)), 4),
            "high_multiplier": round(float(np.exp(overall_q90)), 4),
        },
        "by_city": by_city,
    }


def train_and_evaluate() -> None:
    """Run full training, CV, nested CV, city-wise evaluation, and persistence."""
    print("=" * 76)
    print("STAGE 3: UPGRADED MODEL TRAINING, NESTED CV & EVALUATION")
    print("=" * 76)

    raw_df = load_dataset(DATASET_PATH)
    clean_df, clean_stats = clean_base_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(clean_df)
    X_train_filt, y_train_filt, n_train_pps_removed = filter_training_price_errors(X_train, y_train)

    print(
        f"Train rows (filtered): {len(X_train_filt):,} "
        f"(removed {n_train_pps_removed} extreme PPS errors) | "
        f"Untouched Test rows: {len(X_test):,}"
    )

    models, nested_cv_results = tune_and_build_models(X_train_filt, y_train_filt)
    outer_cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    pps_test = y_test / X_test["Area"]
    clean_test_mask = ((pps_test >= PPS_MIN_THRESHOLD) & (pps_test <= PPS_MAX_THRESHOLD)).values

    for name, (pipeline, hyperparams) in models.items():
        print(f"\nEvaluating {name} with {CV_FOLDS}-fold Cross-Validation...")
        t0 = time.perf_counter()
        n_jobs_cv = 1 if name in {"Random Forest", "XGBoost"} else -1
        cv_results = cross_validate(
            pipeline,
            X_train_filt,
            y_train_filt,
            cv=outer_cv,
            scoring=scoring,
            n_jobs=n_jobs_cv,
        )
        cv_rmse_l = -cv_results["test_rmse"] / 1e5
        cv_mae_l = -cv_results["test_mae"] / 1e5
        cv_r2 = cv_results["test_r2"]

        t_fit_start = time.perf_counter()
        pipeline.fit(X_train_filt, y_train_filt)
        fit_seconds = time.perf_counter() - t_fit_start

        train_pred = pipeline.predict(X_train_filt)
        test_pred = pipeline.predict(X_test)

        train_metrics = compute_regression_metrics(y_train_filt.values, train_pred)
        test_metrics = compute_regression_metrics(y_test.values, test_pred)
        clean_test_metrics = compute_regression_metrics(
            y_test.values[clean_test_mask], test_pred[clean_test_mask]
        )

        fitted_models[name] = pipeline
        test_predictions[name] = test_pred

        comparison_rows.append(
            {
                "Model": name,
                "CV_RMSE_Lakhs": round(float(cv_rmse_l.mean()), 2),
                "CV_RMSE_Std_Lakhs": round(float(cv_rmse_l.std()), 2),
                "CV_MAE_Lakhs": round(float(cv_mae_l.mean()), 2),
                "CV_R2": round(float(cv_r2.mean()), 4),
                "Train_RMSE_Lakhs": round(train_metrics["RMSE_Lakhs"], 2),
                "Train_R2": round(train_metrics["R2"], 4),
                "Test_MAE_INR": round(test_metrics["MAE_INR"], 2),
                "Test_MSE_INR2": round(test_metrics["MSE_INR2"], 2),
                "Test_RMSE_INR": round(test_metrics["RMSE_INR"], 2),
                "Test_MAE_Lakhs": round(test_metrics["MAE_Lakhs"], 2),
                "Test_MedAE_Lakhs": round(test_metrics["MedAE_Lakhs"], 2),
                "Test_RMSE_Lakhs": round(test_metrics["RMSE_Lakhs"], 2),
                "Test_R2": round(test_metrics["R2"], 4),
                "Test_Log10_R2": round(test_metrics["Log10_R2"], 4),
                "Test_CleanPPS_R2": round(clean_test_metrics["R2"], 4),
                "Test_CleanPPS_MAE_Lakhs": round(clean_test_metrics["MAE_Lakhs"], 2),
                "Fit_Time_Sec": round(float(fit_seconds), 2),
                "Total_Eval_Sec": round(float(time.perf_counter() - t0), 2),
                "Hyperparameters": json.dumps(hyperparams),
            }
        )

    comparison_df = save_comparison_table(comparison_rows, MODEL_COMPARISON_PATH)
    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_pipeline = fitted_models[best_model_name]

    print("\n--- MODEL COMPARISON SUMMARY (Sorted by 5-Fold CV RMSE) ---")
    display_cols = [
        "Model",
        "CV_RMSE_Lakhs",
        "CV_MAE_Lakhs",
        "CV_R2",
        "Train_R2",
        "Test_MAE_Lakhs",
        "Test_MedAE_Lakhs",
        "Test_RMSE_Lakhs",
        "Test_R2",
        "Test_Log10_R2",
    ]
    print(comparison_df[display_cols].to_string(index=False))
    print(f"\nSelected Best Model (by 5-fold CV RMSE): {best_model_name}")

    # City-wise evaluation on untouched test set
    city_df = compute_city_wise_metrics(X_test, y_test, test_predictions[best_model_name], CITY_WISE_METRICS_PATH)
    print("\n--- CITY-WISE UNTOUCHED TEST METRICS ---")
    print(city_df.to_string(index=False))

    # Empirical OOF uncertainty intervals for the winning model
    print("\nComputing empirical out-of-fold uncertainty quantiles...")
    uncertainty_quantiles = compute_oof_uncertainty_quantiles(
        best_pipeline, X_train_filt, y_train_filt, outer_cv
    )

    # Generate all 5 evaluation plots
    saved_plots = generate_evaluation_visualizations(
        comparison_df=comparison_df,
        y_test=y_test,
        predictions_by_model=test_predictions,
        best_pipeline=best_pipeline,
        best_model_name=best_model_name,
        city_df=city_df,
    )

    # Persist model artifacts cleanly in both `models/` and `artifacts/`
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    joblib.dump(best_pipeline, BEST_MODEL_PATH, compress=3)
    joblib.dump(best_pipeline.named_steps["preprocessor"], PREPROCESSOR_PATH, compress=3)

    fi_df = extract_feature_importance(best_pipeline, top_n=25)
    top_features = fi_df.to_dict(orient="records") if fi_df is not None else []

    # Record training-set location counts for reliability indicators (no test leakage)
    city_locations = (
        X_train_filt.groupby(CITY_COLUMN)["Location"]
        .value_counts()
        .groupby(level=0)
        .apply(lambda s: s.index.get_level_values(1).tolist())
        .to_dict()
    )
    location_counts = {
        f"{c} - {loc}": int(cnt)
        for (c, loc), cnt in X_train_filt.groupby([CITY_COLUMN, "Location"]).size().items()
    }

    metadata = {
        "platform_name": "EstateIQ",
        "model_version": "2.0.0",
        "selected_algorithm": best_model_name,
        "selection_criterion": f"Lowest {CV_FOLDS}-fold Cross-Validation RMSE on training data",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": TARGET_COLUMN,
        "target_unit": "INR",
        "input_features": get_expected_input_columns(),
        "supported_cities": sorted(X_train_filt[CITY_COLUMN].unique().tolist()),
        "city_locations": city_locations,
        "train_location_counts": location_counts,
        "training_configuration": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "location_encoding": json.loads(str(best_row["Hyperparameters"])).get("encoding", "target"),
            "pps_filter_train_only": [PPS_MIN_THRESHOLD, PPS_MAX_THRESHOLD],
            "initial_raw_rows": clean_stats["initial_rows"],
            "duplicates_removed": clean_stats["duplicates_removed"],
            "train_rows_after_pps_filter": len(X_train_filt),
            "test_rows": len(X_test),
            "hyperparameters": json.loads(str(best_row["Hyperparameters"])),
        },
        "evaluation_metrics": {
            "cv_rmse_lakhs": float(best_row["CV_RMSE_Lakhs"]),
            "cv_mae_lakhs": float(best_row["CV_MAE_Lakhs"]),
            "cv_r2": float(best_row["CV_R2"]),
            "test_mae_inr": float(best_row["Test_MAE_INR"]),
            "test_mse_inr2": float(best_row["Test_MSE_INR2"]),
            "test_rmse_inr": float(best_row["Test_RMSE_INR"]),
            "test_mae_lakhs": float(best_row["Test_MAE_Lakhs"]),
            "test_medae_lakhs": float(best_row["Test_MedAE_Lakhs"]),
            "test_rmse_lakhs": float(best_row["Test_RMSE_Lakhs"]),
            "test_r2": float(best_row["Test_R2"]),
            "test_log10_r2": float(best_row["Test_Log10_R2"]),
            "test_clean_pps_r2": float(best_row["Test_CleanPPS_R2"]),
            "test_clean_pps_mae_lakhs": float(best_row["Test_CleanPPS_MAE_Lakhs"]),
        },
        "nested_cv_results": nested_cv_results,
        "uncertainty_quantiles": uncertainty_quantiles,
        "city_wise_metrics": city_df.to_dict(orient="records"),
        "all_models_comparison": comparison_df.drop(columns=["Hyperparameters"]).to_dict(orient="records"),
        "top_feature_importances": top_features,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved best model to        : {MODEL_PATH} and {BEST_MODEL_PATH}")
    print(f"Saved preprocessor to      : {PREPROCESSOR_PATH}")
    print(f"Saved metadata to          : {METADATA_PATH}")
    print(f"Saved comparison table to  : {MODEL_COMPARISON_PATH}")
    print(f"Saved city-wise metrics to : {CITY_WISE_METRICS_PATH}")
    print("Saved evaluation plots:")
    for p in saved_plots:
        print(f"  - {p}")
    print("=" * 76)


if __name__ == "__main__":
    train_and_evaluate()
