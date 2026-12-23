"""Page 11: Admin & Model Monitoring Dashboard."""

from __future__ import annotations

import os

import plotly.express as px
import streamlit as st

from src.market_analysis import compute_drift_report
from src.storage import get_aggregate_usage_stats
from src.ui_helpers import (
    ensure_session_defaults,
    get_market_data,
    get_predictor,
    style_plotly_figure,
)

ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata

st.title("Admin & Model Monitoring", icon=":material/admin_panel_settings:")


def _get_admin_password() -> str | None:
    env_pw = os.getenv("ESTATEIQ_ADMIN_PASSWORD")
    if env_pw and env_pw.strip():
        return env_pw.strip()
    try:
        sec_pw = st.secrets.get("ESTATEIQ_ADMIN_PASSWORD")
        if sec_pw and str(sec_pw).strip():
            return str(sec_pw).strip()
    except Exception:
        pass
    return None


admin_secret = _get_admin_password()
if admin_secret:
    if not st.session_state.get("admin_authenticated", False):
        st.info("Admin authentication is enabled via environment/secrets configuration.", icon=":material/lock:")
        entered = st.text_input("Admin passphrase", type="password", key="admin_pw_input")
        if st.button("Unlock Admin Console", type="primary", key="admin_unlock_btn"):
            if entered == admin_secret:
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid admin passphrase.", icon=":material/error:")
        st.stop()
else:
    st.caption(
        "Portfolio demo mode (set `ESTATEIQ_ADMIN_PASSWORD` in environment or `.streamlit/secrets.toml` to enforce password gating). "
        "Only anonymized aggregate counts are shown; private user session rows are never exposed here."
    )

market_df, market_meta = get_market_data()
usage = get_aggregate_usage_stats()
train_cfg = metadata.get("training_configuration", {})
eval_m = metadata.get("evaluation_metrics", {})

st.subheader("1. Dataset & Data Quality Audit")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Raw Records", f"{market_meta['initial_rows']:,}", border=True)
d2.metric("Duplicates Removed", f"{market_meta['duplicates_removed']:,}", border=True)
d3.metric("Clean Unique Records", f"{market_meta['clean_rows']:,}", border=True)
d4.metric("Unique (City, Locality)", f"{market_meta['unique_localities']:,}", border=True)

sentinel_rate = (1.0 - float(market_df["AmenitiesDisclosed"].mean())) * 100.0
st.info(
    f"**Disguised Missing Value Audit (Sentinel `9`):** {sentinel_rate:.1f}% of deduplicated listings "
    f"have undisclosed amenity columns (decoded `9 -> NaN` + `AmenitiesDisclosed` indicator). "
    f"Source file modified: `{market_meta['dataset_modified_utc']}`.",
    icon=":material/fact_check:",
)

st.subheader("2. Model Registry & Evaluation Snapshot")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Active Algorithm", metadata.get("selected_algorithm", "Unknown"), border=True)
m2.metric("Model Version", metadata.get("model_version", "2.0.0"), border=True)
m3.metric("Test MedAE", f"INR {eval_m.get('test_medae_lakhs', 0):.2f} L", border=True)
m4.metric("5-Fold CV RMSE", f"INR {eval_m.get('cv_rmse_lakhs', 0):.2f} L", border=True)
st.caption(f"Last trained (UTC): `{metadata.get('trained_at_utc', 'Unknown')}` | Random State: `{train_cfg.get('random_state', 42)}`")

st.subheader("3. Anonymized Prediction Usage & Drift Monitoring")
u1, u2, u3, u4 = st.columns(4)
u1.metric("Total Predictions Logged", f"{usage['total_predictions']:,}", border=True)
u2.metric("Distinct Sessions", f"{usage['unique_sessions']:,}", border=True)
u3.metric("Avg Queried Area", f"{usage['avg_area']:,.1f} sq. ft.", border=True)
u4.metric("Avg Estimated Price", f"INR {usage['avg_predicted_lakhs']:.2f} L", border=True)

if not usage["by_city"].empty:
    fig_use = px.bar(
        usage["by_city"],
        x="city",
        y="predictions",
        color="avg_lakhs",
        title="Anonymized Prediction Volume by City",
        labels={"city": "City", "predictions": "Predictions"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_use, 340),
        width="stretch",
        alt="Bar chart of anonymized prediction counts grouped by city",
    )

drift_df = compute_drift_report(market_df, usage["recent_numeric_inputs"])
if not drift_df.empty:
    st.markdown("#### Live Query vs. Historical Training Distribution (Drift Check)")
    st.dataframe(
        drift_df,
        width="stretch",
        hide_index=True,
        alt="Feature drift comparison between historical dataset and recent user queries",
    )
else:
    st.info("No live predictions logged in SQLite yet to compute distribution drift.")
