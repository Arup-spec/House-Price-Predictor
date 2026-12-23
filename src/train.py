"""Model training, hyperparameter tuning, cross-validation, and model selection.

Trains three regression algorithms on identical, leak-free splits:
1. LinearRegression (baseline on raw INR target)
2. RandomForestRegressor (with log1p/expm1 target transform + RandomizedSearchCV)
3. GradientBoostingRegressor (with log1p/expm1 target transform + RandomizedSearchCV)

Model selection is based strictly on 5-fold Cross-Validation RMSE on the
training set (never on training-set fit), then evaluated once on the untouched
test set and persisted to `artifacts/best_model.joblib` + `artifacts/metadata.json`.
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    CITY_COLUMN,
    CV_FOLDS,
    DATASET_PATH,
    METADATA_PATH,
    MIN_LOCATION_FREQUENCY,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PPS_MAX_THRESHOLD,
    PPS_MIN_THRESHOLD,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_utils import load_dataset
from src.evaluate import (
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


def build_model_pipeline(regressor: Any, feature_columns: List[str], use_log_target: bool) -> Pipeline:
    """Wrap preprocessing + regressor (with optional log1p target transform)."""
    preprocessor = build_preprocessing_pipeline(
        available_columns=feature_columns,
        min_location_frequency=MIN_LOCATION_FREQUENCY,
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
) -> Dict[str, Tuple[Pipeline, Dict[str, Any]]]:
    """Build baseline LinearRegression and tune RF & GBR via RandomizedSearchCV."""
    feature_cols = list(X_train.columns)
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Baseline: Linear Regression (raw target avoids expm1 blow-up on extreme Areas)
    lr_pipeline = build_model_pipeline(LinearRegression(), feature_cols, use_log_target=False)

    # 2. Random Forest Regressor (log1p target + RandomizedSearchCV)
    print("Tuning RandomForestRegressor via 3-fold RandomizedSearchCV...")
    rf_base = build_model_pipeline(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        feature_cols,
        use_log_target=True,
    )
    rf_param_dist = {
        "model__regressor__n_estimators": [120, 180, 240],
        "model__regressor__max_depth": [16, 22, 28, None],
        "model__regressor__min_samples_leaf": [2, 3, 5],
        "model__regressor__max_features": ["sqrt", 0.2, 0.35],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_base,
        param_distributions=rf_param_dist,
        n_iter=6,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=1,  # RandomForest already uses n_jobs=-1 internally
        verbose=0,
    )
    rf_search.fit(X_train, y_train)
    rf_best_params = {
        k.replace("model__regressor__", ""): v for k, v in rf_search.best_params_.items()
    }
    print(f"  Best RF params: {rf_best_params}")

    # 3. Gradient Boosting Regressor (log1p target + RandomizedSearchCV)
    print("Tuning GradientBoostingRegressor via 3-fold RandomizedSearchCV...")
    gbr_base = build_model_pipeline(
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        feature_cols,
        use_log_target=True,
    )
    gbr_param_dist = {
        "model__regressor__n_estimators": [150, 220, 300],
        "model__regressor__learning_rate": [0.05, 0.08, 0.10],
        "model__regressor__max_depth": [3, 4, 5],
        "model__regressor__min_samples_leaf": [3, 5, 10],
        "model__regressor__subsample": [0.8, 0.9, 1.0],
        "model__regressor__max_features": ["sqrt", 0.25, 0.4],
    }
    gbr_search = RandomizedSearchCV(
        estimator=gbr_base,
        param_distributions=gbr_param_dist,
        n_iter=6,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,  # GBR is single-threaded per fit, so parallelize across folds
        verbose=0,
    )
    gbr_search.fit(X_train, y_train)
    gbr_best_params = {
        k.replace("model__regressor__", ""): v for k, v in gbr_search.best_params_.items()
    }
    print(f"  Best GBR params: {gbr_best_params}")

    return {
        "Linear Regression": (lr_pipeline, {"target_transform": "none"}),
        "Random Forest": (rf_search.best_estimator_, {"target_transform": "log1p", **rf_best_params}),
        "Gradient Boosting": (gbr_search.best_estimator_, {"target_transform": "log1p", **gbr_best_params}),
    }


def train_and_evaluate() -> None:
    """Run the full training, CV comparison, test evaluation, and saving workflow."""
    print("=" * 74)
    print("PHASE 4: MODEL TRAINING, CROSS-VALIDATION & EVALUATION")
    print("=" * 74)

    raw_df = load_dataset(DATASET_PATH)
    clean_df, clean_stats = clean_base_dataset(raw_df)
    X_train, X_test, y_train, y_test = split_dataset(clean_df)
    X_train_filt, y_train_filt, n_train_pps_removed = filter_training_price_errors(X_train, y_train)

    print(
        f"Train rows (filtered): {len(X_train_filt):,} "
        f"(removed {n_train_pps_removed} extreme PPS errors) | "
        f"Untouched Test rows: {len(X_test):,}"
    )

    models = tune_and_build_models(X_train_filt, y_train_filt)
    outer_cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    # Also track clean-PPS slice on test set for transparent outlier diagnostics
    pps_test = y_test / X_test["Area"]
    clean_test_mask = ((pps_test >= PPS_MIN_THRESHOLD) & (pps_test <= PPS_MAX_THRESHOLD)).values

    for name, (pipeline, hyperparams) in models.items():
        print(f"\nEvaluating {name} with {CV_FOLDS}-fold Cross-Validation...")
        t0 = time.perf_counter()
        cv_results = cross_validate(
            pipeline,
            X_train_filt,
            y_train_filt,
            cv=outer_cv,
            scoring=scoring,
            n_jobs=1 if name == "Random Forest" else -1,
        )
        cv_rmse_l = -cv_results["test_rmse"] / 1e5
        cv_mae_l = -cv_results["test_mae"] / 1e5
        cv_r2 = cv_results["test_r2"]

        # Fit on full filtered training split and evaluate on train + untouched test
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

    # Select best model strictly by lowest 5-fold CV RMSE (validation performance)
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

    # Generate all 4 evaluation visualizations
    saved_plots = generate_evaluation_visualizations(
        comparison_df=comparison_df,
        y_test=y_test,
        predictions_by_model=test_predictions,
        best_pipeline=best_pipeline,
        best_model_name=best_model_name,
    )

    # Persist best model + comprehensive metadata for Phase 5 & Streamlit
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)

    fi_df = extract_feature_importance(best_pipeline, top_n=20)
    top_features = fi_df.to_dict(orient="records") if fi_df is not None else []

    # Collect valid cities & top locations from training data for UI dropdowns
    city_locations = (
        X_train_filt.groupby(CITY_COLUMN)["Location"]
        .value_counts()
        .groupby(level=0)
        .apply(lambda s: s.index.get_level_values(1).tolist())
        .to_dict()
    )

    metadata = {
        "selected_algorithm": best_model_name,
        "selection_criterion": f"Lowest {CV_FOLDS}-fold Cross-Validation RMSE on training data",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": TARGET_COLUMN,
        "target_unit": "INR",
        "input_features": get_expected_input_columns(),
        "supported_cities": sorted(X_train_filt[CITY_COLUMN].unique().tolist()),
        "city_locations": city_locations,
        "training_configuration": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "min_location_frequency": MIN_LOCATION_FREQUENCY,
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
        "all_models_comparison": comparison_df.drop(columns=["Hyperparameters"]).to_dict(orient="records"),
        "top_feature_importances": top_features,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved best model to : {MODEL_PATH}")
    print(f"Saved metadata to   : {METADATA_PATH}")
    print(f"Saved comparison to : {MODEL_COMPARISON_PATH}")
    print("Saved evaluation visualizations:")
    for p in saved_plots:
        print(f"  - {p}")
    print("=" * 74)


if __name__ == "__main__":
    train_and_evaluate()
