"""Model evaluation metrics, city-wise diagnostics, and evaluation plots.

Computes MAE, MSE, RMSE, R^2, Median Absolute Error, and Log10-R^2,
persists `reports/model_comparison.csv` and `reports/city_wise_metrics.csv`,
and generates visualizations `08` through `12`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import (
    CITY_COLUMN,
    CITY_WISE_METRICS_PATH,
    MODEL_COMPARISON_PATH,
    VISUALIZATIONS_DIR,
)

sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
    }
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard and skew-aware regression evaluation metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    med_ae = float(median_absolute_error(y_true_arr, y_pred_arr))

    y_true_pos = np.maximum(y_true_arr, 1.0)
    y_pred_pos = np.maximum(y_pred_arr, 1.0)
    log_r2 = float(r2_score(np.log10(y_true_pos), np.log10(y_pred_pos)))

    return {
        "MAE_INR": mae,
        "MSE_INR2": mse,
        "RMSE_INR": rmse,
        "MAE_Lakhs": mae / 1e5,
        "RMSE_Lakhs": rmse / 1e5,
        "MedAE_Lakhs": med_ae / 1e5,
        "R2": r2,
        "Log10_R2": log_r2,
    }


def compute_city_wise_metrics(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_path: Path = CITY_WISE_METRICS_PATH,
) -> pd.DataFrame:
    """Evaluate the winning model per city on the untouched test split."""
    rows: List[Dict[str, Any]] = []
    for city in sorted(X_test[CITY_COLUMN].unique()):
        mask = (X_test[CITY_COLUMN] == city).values
        m = compute_regression_metrics(y_test.values[mask], y_pred[mask])
        rows.append(
            {
                "City": city,
                "Test_Listings": int(mask.sum()),
                "Median_Actual_Lakhs": round(float(np.median(y_test.values[mask]) / 1e5), 2),
                "MAE_Lakhs": round(m["MAE_Lakhs"], 2),
                "MedAE_Lakhs": round(m["MedAE_Lakhs"], 2),
                "RMSE_Lakhs": round(m["RMSE_Lakhs"], 2),
                "R2": round(m["R2"], 4),
                "Log10_R2": round(m["Log10_R2"], 4),
            }
        )
    city_df = pd.DataFrame(rows).sort_values("MedAE_Lakhs", ascending=True).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    city_df.to_csv(output_path, index=False)
    return city_df


def save_comparison_table(
    rows: List[Dict[str, Any]],
    output_path: Path = MODEL_COMPARISON_PATH,
) -> pd.DataFrame:
    """Save the objective CV, train, and test comparison table to CSV."""
    df = pd.DataFrame(rows).sort_values("CV_RMSE_Lakhs", ascending=True).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def plot_model_comparison(comparison_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot Validation (5-fold CV) vs. Test RMSE, MAE, and R^2 across all models."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    axes[0].bar(x - width / 2, comparison_df["CV_RMSE_Lakhs"], width, label="5-Fold CV", color="#4C78A8")
    axes[0].bar(x + width / 2, comparison_df["Test_RMSE_Lakhs"], width, label="Test Set", color="#F58518")
    axes[0].set_title("RMSE Comparison (Lower is Better)")
    axes[0].set_ylabel("RMSE (INR Lakhs)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=16, ha="right")
    axes[0].legend(loc="upper left", ncol=2, frameon=True)
    for i, (cv_v, te_v) in enumerate(zip(comparison_df["CV_RMSE_Lakhs"], comparison_df["Test_RMSE_Lakhs"])):
        axes[0].text(i - width / 2, cv_v + 2, f"{cv_v:.1f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + width / 2, te_v + 2, f"{te_v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(comparison_df["CV_RMSE_Lakhs"].max(), comparison_df["Test_RMSE_Lakhs"].max()) * 1.26)

    axes[1].bar(x - width / 2, comparison_df["CV_MAE_Lakhs"], width, label="5-Fold CV", color="#4C78A8")
    axes[1].bar(x + width / 2, comparison_df["Test_MAE_Lakhs"], width, label="Test Set", color="#F58518")
    axes[1].set_title("MAE Comparison (Lower is Better)")
    axes[1].set_ylabel("MAE (INR Lakhs)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=16, ha="right")
    axes[1].legend(loc="upper left", ncol=2, frameon=True)
    for i, (cv_v, te_v) in enumerate(zip(comparison_df["CV_MAE_Lakhs"], comparison_df["Test_MAE_Lakhs"])):
        axes[1].text(i - width / 2, cv_v + 1, f"{cv_v:.1f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(i + width / 2, te_v + 1, f"{te_v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(comparison_df["CV_MAE_Lakhs"].max(), comparison_df["Test_MAE_Lakhs"].max()) * 1.26)

    axes[2].bar(x - width / 2, comparison_df["CV_R2"], width, label="5-Fold CV R^2", color="#54A24B")
    axes[2].bar(x + width / 2, np.maximum(comparison_df["Test_Log10_R2"], 0.0), width, label="Test Log10-R^2", color="#72B7B2")
    axes[2].set_title("Explained Variance (Higher is Better)")
    axes[2].set_ylabel("Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models, rotation=16, ha="right")
    axes[2].legend(loc="upper right", frameon=True)
    for i, (r2_v, lr2_v) in enumerate(zip(comparison_df["CV_R2"], comparison_df["Test_Log10_R2"])):
        axes[2].text(i - width / 2, max(r2_v, 0) + 0.01, f"{r2_v:.3f}", ha="center", va="bottom", fontsize=8)
        axes[2].text(i + width / 2, max(lr2_v, 0) + 0.01, f"{lr2_v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_ylim(0, max(comparison_df["CV_R2"].max(), comparison_df["Test_Log10_R2"].max()) * 1.28)

    fig.suptitle("Regression Model Comparison (5-Fold CV vs. Untouched Test Set)", fontsize=13.5, fontweight="bold", y=1.03)
    path = out_dir / "08_model_performance_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_actual_vs_predicted(
    y_test: pd.Series,
    predictions_by_model: Dict[str, np.ndarray],
    out_dir: Path,
) -> Path:
    """Plot Actual vs. Predicted prices (Lakhs, log scale) across models."""
    items = list(predictions_by_model.items())
    n_models = len(items)
    ncols = 3 if n_models > 3 else n_models
    nrows = int(np.ceil(n_models / ncols))
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.9 * nrows))
    axes = np.atleast_1d(axes_grid).ravel()

    y_actual_l = np.asarray(y_test, dtype=float) / 1e5
    min_val = max(10.0, float(np.percentile(y_actual_l, 0.5)))
    max_val = float(np.percentile(y_actual_l, 99.8))

    for ax, (name, pred_inr) in zip(axes, items):
        y_pred_l = np.asarray(pred_inr, dtype=float) / 1e5
        pos_mask = y_pred_l > 0
        n_nonpos = int((~pos_mask).sum())

        ax.scatter(y_actual_l[pos_mask], y_pred_l[pos_mask], alpha=0.24, s=11, color="#4C78A8", edgecolor="none")
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min_val * 0.8, max_val * 1.3)
        ax.set_ylim(min_val * 0.8, max_val * 1.3)

        metrics = compute_regression_metrics(y_test.values, pred_inr)
        subtitle = f"R2={metrics['R2']:.3f} | LogR2={metrics['Log10_R2']:.3f} | MedAE={metrics['MedAE_Lakhs']:.1f}L"
        if n_nonpos > 0:
            subtitle += f"\n({n_nonpos} non-positive preds omitted)"
        ax.set_title(f"{name}\n{subtitle}", fontsize=9.5)
        ax.set_xlabel("Actual Price (Lakhs, log)")
        ax.set_ylabel("Predicted Price (Lakhs, log)")
        ax.legend(loc="upper left", fontsize=8)

    for extra_ax in axes[n_models:]:
        extra_ax.set_visible(False)

    fig.suptitle("Actual vs. Predicted Property Prices (Untouched Test Set)", fontsize=13.5, fontweight="bold", y=1.02)
    path = out_dir / "09_actual_vs_predicted.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_residual_analysis(
    y_test: pd.Series,
    best_pred: np.ndarray,
    best_model_name: str,
    out_dir: Path,
) -> Path:
    """Plot residuals vs. predicted values and log-residual distribution."""
    actual_l = np.asarray(y_test, dtype=float) / 1e5
    pred_l = np.asarray(best_pred, dtype=float) / 1e5
    residuals_l = actual_l - pred_l

    safe_actual = np.maximum(actual_l, 1e-3)
    safe_pred = np.maximum(pred_l, 1e-3)
    log_residuals = np.log10(safe_actual / safe_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    vis_mask = np.abs(residuals_l) <= 500
    axes[0].scatter(pred_l[vis_mask], residuals_l[vis_mask], alpha=0.25, s=12, color="#4C78A8", edgecolor="none")
    axes[0].axhline(0, color="#E45756", linestyle="--", linewidth=1.6)
    axes[0].set_xscale("log")
    axes[0].set_title(f"Residuals vs. Predicted ({best_model_name})\n(|Residual| <= 500L; {int((~vis_mask).sum())} tail pts)")
    axes[0].set_xlabel("Predicted Price (INR Lakhs, log)")
    axes[0].set_ylabel("Residual = Actual - Predicted (INR Lakhs)")

    sns.histplot(log_residuals, bins=55, kde=True, color="#54A24B", ax=axes[1])
    axes[1].axvline(0, color="#E45756", linestyle="--", linewidth=1.6, label="Zero Error")
    axes[1].axvline(np.median(log_residuals), color="#F58518", linestyle=":", linewidth=1.8, label=f"Median: {np.median(log_residuals):.3f}")
    axes[1].set_title("Log10(Actual / Predicted) Error Distribution")
    axes[1].set_xlabel("log10(Actual / Predicted)")
    axes[1].set_ylabel("Number of Test Properties")
    axes[1].legend()

    fig.suptitle(f"Residual Diagnostics — Best Model ({best_model_name})", fontsize=13.5, fontweight="bold", y=1.03)
    path = out_dir / "10_residual_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def extract_feature_importance(best_pipeline: Any, top_n: int = 20) -> pd.DataFrame | None:
    """Extract top feature importances or coefficients from the fitted best pipeline."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()

    model_step = best_pipeline.named_steps["model"]
    estimator = getattr(model_step, "regressor_", model_step)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_)
    else:
        return None

    return (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def plot_feature_importance(
    best_pipeline: Any,
    best_model_name: str,
    out_dir: Path,
    top_n: int = 20,
) -> Path | None:
    """Plot the top N most influential features of the selected model."""
    fi_df = extract_feature_importance(best_pipeline, top_n=top_n)
    if fi_df is None or fi_df.empty:
        return None

    fi_plot = fi_df.sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    bars = ax.barh(fi_plot["Feature"], fi_plot["Importance"], color="#4C78A8", edgecolor="black", linewidth=0.5)
    ax.set_title(f"Top {top_n} Feature Importances — {best_model_name}")
    ax.set_xlabel("Relative Feature Importance")
    max_imp = float(fi_plot["Importance"].max())
    for bar, val in zip(bars, fi_plot["Importance"]):
        ax.text(val + max_imp * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max_imp * 1.18)

    path = out_dir / "11_feature_importance.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_city_wise_performance(city_df: pd.DataFrame, best_model_name: str, out_dir: Path) -> Path:
    """Plot city-wise Median Error and Log10-R^2 on the untouched test set."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_sorted = city_df.sort_values("MedAE_Lakhs", ascending=True)

    bars0 = axes[0].barh(df_sorted["City"], df_sorted["MedAE_Lakhs"], color="#4C78A8", edgecolor="black", linewidth=0.5)
    axes[0].set_title(f"Median Absolute Error by City ({best_model_name})")
    axes[0].set_xlabel("Median Absolute Error (INR Lakhs)")
    for b, v in zip(bars0, df_sorted["MedAE_Lakhs"]):
        axes[0].text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f} L", va="center", fontsize=8.5)
    axes[0].set_xlim(0, df_sorted["MedAE_Lakhs"].max() * 1.2)

    bars1 = axes[1].barh(df_sorted["City"], df_sorted["Log10_R2"], color="#54A24B", edgecolor="black", linewidth=0.5)
    axes[1].set_title(f"Log10-R^2 Explained Variance by City ({best_model_name})")
    axes[1].set_xlabel("Log10-R^2 Score")
    for b, v in zip(bars1, df_sorted["Log10_R2"]):
        axes[1].text(max(v, 0) + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(0.5, df_sorted["Log10_R2"].max() * 1.22))

    fig.suptitle(f"City-Wise Test Performance Diagnostics — {best_model_name}", fontsize=13.5, fontweight="bold", y=1.03)
    path = out_dir / "12_city_wise_performance.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_evaluation_visualizations(
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    predictions_by_model: Dict[str, np.ndarray],
    best_pipeline: Any,
    best_model_name: str,
    city_df: pd.DataFrame | None = None,
    out_dir: Path = VISUALIZATIONS_DIR,
) -> List[Path]:
    """Generate and save all evaluation plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = [
        plot_model_comparison(comparison_df, out_dir),
        plot_actual_vs_predicted(y_test, predictions_by_model, out_dir),
        plot_residual_analysis(y_test, predictions_by_model[best_model_name], best_model_name, out_dir),
    ]
    fi_path = plot_feature_importance(best_pipeline, best_model_name, out_dir)
    if fi_path is not None:
        saved.append(fi_path)
    if city_df is not None and not city_df.empty:
        saved.append(plot_city_wise_performance(city_df, best_model_name, out_dir))
    return saved
