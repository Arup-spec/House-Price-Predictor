"""Page 9: Bulk CSV Property Prediction with Strict Row Validation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    ensure_session_defaults,
    get_predictor,
    render_valuation_disclaimer,
    style_plotly_figure,
)

ensure_session_defaults()
predictor = get_predictor()

st.title("Bulk Property Prediction (CSV)", icon=":material/upload_file:")
st.caption(
    "Upload a CSV of residential properties to validate every row, surface invalid records transparently, "
    "and batch-predict valid properties."
)

sample_template = pd.DataFrame(
    [
        {"City": "Mumbai", "Location": "Andheri West", "Area": 1150, "No. of Bedrooms": 2, "Resale": 1, "CarParking": 1},
        {"City": "Bangalore", "Location": "Whitefield", "Area": 1450, "No. of Bedrooms": 3, "Resale": 0, "CarParking": 1},
        {"City": "Hyderabad", "Location": "Kondapur", "Area": 1600, "No. of Bedrooms": 3, "Resale": 0, "CarParking": 1},
    ]
)

with st.expander("Required CSV format & sample template", icon=":material/description:"):
    st.write(
        "Required columns: **`City`**, **`Location`**, **`Area`**, **`No. of Bedrooms`**. "
        "Optional columns: `Resale` (`0`/`1`) and any of the 35 amenity columns (`0`, `1`, or `9` for undisclosed)."
    )
    st.download_button(
        "Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="estateiq_bulk_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )

uploaded_file = st.file_uploader("Upload property CSV file", type=["csv"], key="bulk_uploader")

if uploaded_file is not None:
    try:
        raw_upload = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}", icon=":material/error:")
        st.stop()

    progress_bar = st.progress(0.0, text="Validating rows and running batch inference...")
    try:
        results_df, invalid_df, summary = predictor.predict_bulk_dataframe(
            raw_upload,
            chunk_size=500,
            progress_callback=lambda frac: progress_bar.progress(frac, text=f"Processing batch ({int(frac * 100)}%)..."),
        )
        progress_bar.progress(1.0, text="Batch processing complete.")
    except ValueError as exc:
        progress_bar.empty()
        st.error(f"CSV validation error: {exc}", icon=":material/error:")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Uploaded Rows", f"{summary['total_rows']:,}", border=True)
    k2.metric("Valid Predicted Rows", f"{summary['valid_rows']:,}", border=True)
    k3.metric("Rejected Invalid Rows", f"{summary['invalid_rows']:,}", border=True)
    med_str = f"INR {summary.get('median_predicted_lakhs', 0):.2f} L" if summary["valid_rows"] > 0 else "N/A"
    k4.metric("Batch Median Estimate", med_str, border=True)

    if not invalid_df.empty:
        st.warning(
            f"{len(invalid_df)} row(s) failed validation and were NOT silently discarded. Review exact reasons below:",
            icon=":material/warning:",
        )
        st.dataframe(
            invalid_df,
            width="stretch",
            hide_index=True,
            alt="Invalid CSV rows with source row numbers and specific validation errors",
        )

    if not results_df.empty:
        st.subheader("Batch Valuation Results")
        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True,
            alt="Predicted prices for all validated rows in the uploaded CSV",
        )
        st.download_button(
            "Download Predictions CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="estateiq_bulk_predictions.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
        )

        fig = px.histogram(
            results_df,
            x="Predicted_Price_Lakhs",
            color="City",
            nbins=30,
            title="Distribution of Predicted Batch Valuations (INR Lakhs)",
        )
        st.plotly_chart(
            style_plotly_figure(fig, 360),
            width="stretch",
            alt="Histogram of predicted batch property prices grouped by city",
        )

render_valuation_disclaimer()
