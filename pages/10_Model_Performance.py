"""Page 10: Dedicated Machine Learning Model Performance Centre."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.config import VISUALIZATIONS_DIR
from src.ui_helpers import (
    ensure_session_defaults,
    get_city_metrics_df,
    get_comparison_df,
    get_predictor,
    style_plotly_figure,
)

ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata
eval_metrics = metadata.get("evaluation_metrics", {})
train_cfg = metadata.get("training_configuration", {})

st.title("Model Performance Centre", icon=":material/analytics:")
st.caption(
    "Genuine evaluation results from 5-fold CV, Nested CV, and the untouched 20% test split "
    f"({train_cfg.get('train_rows_after_pps_filter', 0):,} training / {train_cfg.get('test_rows', 0):,} test records)."
)

# Top KPI Row
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Selected Model", metadata.get("selected_algorithm", "XGBoost"), border=True)
m2.metric("Test R²", f"{eval_metrics.get('test_r2', 0):.4f}", border=True)
m3.metric("Test Log10-R²", f"{eval_metrics.get('test_log10_r2', 0):.4f}", border=True)
m4.metric("Test MAE", f"INR {eval_metrics.get('test_mae_lakhs', 0):.2f} L", border=True)
m5.metric("Test MedAE", f"INR {eval_metrics.get('test_medae_lakhs', 0):.2f} L", border=True)

m6, m7, m8, m9 = st.columns(4)
m6.metric("Test RMSE", f"INR {eval_metrics.get('test_rmse_lakhs', 0):.2f} L", border=True)
m7.metric("5-Fold CV RMSE", f"INR {eval_metrics.get('cv_rmse_lakhs', 0):.2f} L", border=True)
m8.metric("Clean-PPS Test R²", f"{eval_metrics.get('test_clean_pps_r2', 0):.4f}", border=True)
m9.metric("Training / Test Rows", f"{train_cfg.get('train_rows_after_pps_filter', 0):,} / {train_cfg.get('test_rows', 0):,}", border=True)

# 1. Interactive Model Comparison Charts (Plotly)
comp_df = get_comparison_df()
st.subheader("5-Model Benchmark (5-Fold CV vs. Untouched Test Split)")

c1, c2 = st.columns(2, gap="large")
with c1:
    rmse_melt = comp_df.melt(
        id_vars="Model",
        value_vars=["CV_RMSE_Lakhs", "Test_RMSE_Lakhs"],
        var_name="Split",
        value_name="RMSE_Lakhs",
    )
    fig_rmse = px.bar(
        rmse_melt,
        x="Model",
        y="RMSE_Lakhs",
        color="Split",
        barmode="group",
        title="RMSE Comparison (INR Lakhs, Lower is Better)",
    )
    st.plotly_chart(
        style_plotly_figure(fig_rmse, 370),
        width="stretch",
        alt="Grouped bar chart comparing 5-fold CV and untouched test RMSE across all 5 models",
    )

with c2:
    mae_melt = comp_df.melt(
        id_vars="Model",
        value_vars=["CV_MAE_Lakhs", "Test_MAE_Lakhs", "Test_MedAE_Lakhs"],
        var_name="Metric",
        value_name="Error_Lakhs",
    )
    fig_mae = px.bar(
        mae_melt,
        x="Model",
        y="Error_Lakhs",
        color="Metric",
        barmode="group",
        title="MAE & Median Error Comparison (INR Lakhs, Lower is Better)",
    )
    st.plotly_chart(
        style_plotly_figure(fig_mae, 370),
        width="stretch",
        alt="Grouped bar chart comparing CV MAE, Test MAE, and Test Median AE across all 5 models",
    )

st.dataframe(
    comp_df.drop(columns=["Hyperparameters"], errors="ignore"),
    width="stretch",
    hide_index=True,
    alt="Full quantitative benchmark table comparing 5 regression algorithms",
)

# 2. Nested Cross-Validation & City-Wise Performance
nested = metadata.get("nested_cv_results", {})
if nested:
    st.subheader("Nested Cross-Validation (Unbiased Outer 3-Fold × Inner 3-Fold)")
    nested_df = (
        [{"Model": k, **v} for k, v in nested.items()]
    )
    st.dataframe(
        nested_df,
        width="stretch",
        hide_index=True,
        alt="Nested cross-validation RMSE, MAE, and R-squared results",
    )

city_df = get_city_metrics_df()
st.subheader("City-Wise Untouched Test Performance")
cc1, cc2 = st.columns(2, gap="large")
with cc1:
    fig_city_err = px.bar(
        city_df.sort_values("MedAE_Lakhs"),
        x="MedAE_Lakhs",
        y="City",
        orientation="h",
        color="MAE_Lakhs",
        title="Median Absolute Error by City (INR Lakhs)",
    )
    st.plotly_chart(
        style_plotly_figure(fig_city_err, 360),
        width="stretch",
        alt="Horizontal bar chart of test Median Absolute Error across all 6 Indian cities",
    )
with cc2:
    fig_city_r2 = px.bar(
        city_df.sort_values("Log10_R2"),
        x="Log10_R2",
        y="City",
        orientation="h",
        color="R2",
        title="Explained Variance (Log10-R²) by City",
    )
    st.plotly_chart(
        style_plotly_figure(fig_city_r2, 360),
        width="stretch",
        alt="Horizontal bar chart of Log10-R2 and raw R2 across all 6 Indian cities",
    )

st.dataframe(
    city_df,
    width="stretch",
    hide_index=True,
    alt="City-wise test metrics table showing sample counts, MAE, MedAE, RMSE, and R-squared",
)

with st.expander("Why city-wise accuracy varies & known model limitations", icon=":material/info:"):
    st.markdown(
        "- **Data Completeness Gap:** Hyderabad has only **~4%** undisclosed amenities and few price-entry errors, enabling **R² = 0.834** and **MedAE = INR 9.17 L**. In contrast, Kolkata has **99.1%** undisclosed amenities (`9 -> NaN`), limiting predictive signal.\n"
        "- **Untouched Test Outliers:** ~0.4% of untouched test records contain scraped decimal/order-of-magnitude typos (e.g., 1–2 BHK flats listed at INR 19–23 Cr), heavily inflating raw squared error (`RMSE = 204.2 L`) relative to typical median accuracy (`MedAE = 21.8 L`).\n"
        "- **Missing Structural Features:** Floor level, building age, exact bathroom count, and builder tier are absent from the source CSVs."
    )

st.subheader("Saved Diagnostic Visualizations")
diag_gallery = [
    ("09_actual_vs_predicted.png", "Actual vs. predicted property prices across all 5 candidate models"),
    ("10_residual_analysis.png", "Residuals vs. predicted and log-error distribution centered around zero"),
    ("11_feature_importance.png", "Top 20 feature importances of the winning model"),
    ("12_city_wise_performance.png", "City-wise Median Error and Log10-R2 diagnostics"),
]
d_cols = st.columns(2, gap="medium")
for idx, (fname, alt_txt) in enumerate(diag_gallery):
    p = VISUALIZATIONS_DIR / fname
    if p.exists():
        d_cols[idx % 2].image(str(p), caption=alt_txt, alt=alt_txt, width="stretch")
