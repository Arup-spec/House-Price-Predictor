"""Page 8: Session-Isolated Prediction History & PDF Re-Export."""

from __future__ import annotations

import streamlit as st

from src.explainability import explain_single_prediction
from src.report_generator import generate_valuation_pdf_bytes
from src.storage import clear_session_history, delete_prediction, get_session_history
from src.ui_helpers import ensure_session_defaults, get_predictor

session_id = ensure_session_defaults()
predictor = get_predictor()

st.title("Prediction History & Reports", icon=":material/history:")
st.caption(
    "Your valuation records are persisted in SQLite and strictly isolated to your active browser session."
)

hist_df = get_session_history(session_id)

if hist_df.empty:
    st.info(
        "No valuations saved in this session yet. Generate a prediction on **Overview** or **Smart Property Valuation**.",
        icon=":material/info:",
    )
    st.stop()

st.metric("Saved Session Valuations", f"{len(hist_df):,}", border=True)

display_cols = [
    "id",
    "created_at_utc",
    "city",
    "location",
    "area_sqft",
    "bedrooms",
    "sale_type",
    "predicted_lakhs",
    "price_per_sqft",
    "reliability_tier",
    "model_algorithm",
    "model_version",
]
st.dataframe(
    hist_df[display_cols],
    width="stretch",
    hide_index=True,
    alt="Session-isolated prediction history stored in SQLite",
)

c_dl, c_del_id, c_del_btn, c_clr = st.columns([1.2, 1.0, 1.0, 1.0], vertical_alignment="bottom")
c_dl.download_button(
    "Download CSV",
    data=hist_df.to_csv(index=False).encode("utf-8"),
    file_name="estateiq_session_history.csv",
    mime="text/csv",
    icon=":material/download:",
    width="stretch",
)

selected_id = c_del_id.selectbox(
    "Select Record ID",
    options=hist_df["id"].tolist(),
    key="hist_sel_id",
)
if c_del_btn.button("Delete Selected", icon=":material/delete:", width="stretch", key="hist_del_one"):
    delete_prediction(int(selected_id), session_id)
    st.toast(f"Deleted record #{selected_id}.", icon=":material/check:")
    st.rerun()

if c_clr.button("Clear All History", icon=":material/delete_sweep:", width="stretch", key="hist_clear_all"):
    clear_session_history(session_id)
    st.toast("Cleared all history for this session.", icon=":material/check:")
    st.rerun()

# Regenerate PDF report for selected historical record
st.subheader("Export PDF Report for a Saved Valuation")
sel_row = hist_df[hist_df["id"] == selected_id].iloc[0]
if st.button("Prepare PDF Report for Selected Record", type="primary", icon=":material/picture_as_pdf:", key="hist_prep_pdf"):
    re_res = predictor.predict(
        {
            "City": sel_row["city"],
            "Location": sel_row["location"],
            "Area": float(sel_row["area_sqft"]),
            "No. of Bedrooms": int(sel_row["bedrooms"]),
            "Resale": 1 if sel_row["sale_type"] == "Resale" else 0,
        }
    )
    shap_exp = explain_single_prediction(predictor.pipeline, re_res["input_df"], top_n=8)
    pdf_bytes = generate_valuation_pdf_bytes(re_res, predictor.metadata, shap_exp)
    st.download_button(
        f"Download PDF (#{selected_id} — {sel_row['city']})",
        data=pdf_bytes,
        file_name=f"EstateIQ_Record_{selected_id}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="hist_dl_pdf",
    )
