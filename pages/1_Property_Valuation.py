"""Page 1: Smart Property Valuation with SHAP Factors & PDF Report Export."""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go
import streamlit as st

from src.config import AMENITY_COLUMNS, AMENITY_MISSING_SENTINEL
from src.explainability import explain_single_prediction
from src.report_generator import generate_valuation_pdf_bytes
from src.storage import save_prediction
from src.ui_helpers import (
    ensure_session_defaults,
    get_predictor,
    render_valuation_disclaimer,
    style_plotly_figure,
)

session_id = ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata
cities = metadata.get("supported_cities", ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai", "Kolkata"])
city_locations = metadata.get("city_locations", {})

st.title("Smart Property Valuation", icon=":material/home_work:")
st.caption(
    "Estimate residential property value using the leak-free ML pipeline, inspect local SHAP "
    "contributions, and download a PDF valuation summary."
)

# Apply prefill cleanly BEFORE widgets instantiate (fixes st.session_state sync bug)
prefill = st.session_state.pop("prefill_valuation", None)
if isinstance(prefill, dict):
    st.session_state["val_city"] = prefill.get("City", cities[0])
    c_locs = city_locations.get(st.session_state["val_city"], [])
    p_loc = prefill.get("Location", "")
    if p_loc in c_locs:
        st.session_state["val_loc_select"] = p_loc
    else:
        st.session_state["val_loc_select"] = "Other / Custom Locality..."
        st.session_state["val_loc_custom"] = p_loc or "Central Area"
    st.session_state["val_area"] = int(prefill.get("Area", 1200))
    st.session_state["val_bhk"] = int(prefill.get("No. of Bedrooms", 2))
    st.session_state["val_sale"] = "Resale" if prefill.get("Resale", 0) == 1 else "New Property"

with st.expander("Dataset schema coverage note", icon=":material/info:"):
    st.write(
        "The underlying dataset supports **City**, **Locality**, **Area (sq. ft.)**, "
        "**BHK**, **Sale Type (New / Resale)**, and **35 binary amenity & furnishing-proxy fields** "
        "(`CarParking`, `LiftAvailable`, `PowerBackup`, `AC`, `Wardrobe`, etc.). "
        "Columns for Bathrooms, Balconies, Property Age, and Floor Number are not present in this dataset."
    )

col_form, col_output = st.columns([1.2, 1.05], gap="large")

with col_form:
    with st.container(border=True):
        st.subheader("Property characteristics")
        selected_city = st.selectbox("City", options=cities, key="val_city")
        known_locs = city_locations.get(selected_city, [])
        custom_opt = "Other / Custom Locality..."
        loc_options = known_locs + [custom_opt] if known_locs else [custom_opt]
        loc_choice = st.selectbox("Locality", options=loc_options, key="val_loc_select")
        if loc_choice == custom_opt:
            selected_location = st.text_input("Enter custom locality name", value="Central Area", key="val_loc_custom")
        else:
            selected_location = loc_choice

        r1, r2, r3 = st.columns(3)
        area = r1.number_input("Area (sq. ft.)", min_value=100, max_value=50000, value=1200, step=50, key="val_area")
        bedrooms = r2.number_input("Bedrooms (BHK)", min_value=1, max_value=15, value=2, step=1, key="val_bhk")
        sale_type = r3.segmented_control("Sale type", options=["New Property", "Resale"], default="New Property", key="val_sale")
        resale = 1 if sale_type == "Resale" else 0

        disclose = st.toggle(
            "Specify amenities & furnishing-proxy features (uncheck to leave undisclosed)",
            value=False,
            key="val_disclose",
        )
        amenity_inputs: Dict[str, int] = {}
        if disclose:
            selected_amenities = st.pills(
                "Available amenities & appliances",
                options=AMENITY_COLUMNS,
                selection_mode="multi",
                default=["CarParking", "LiftAvailable", "PowerBackup", "24X7Security"],
                key="val_amenities_pills",
            )
            selected_set = set(selected_amenities or [])
            for a_col in AMENITY_COLUMNS:
                amenity_inputs[a_col] = 1 if a_col in selected_set else 0
        else:
            amenity_inputs["CarParking"] = AMENITY_MISSING_SENTINEL

        predict_btn = st.button("Generate Valuation", type="primary", width="stretch", icon=":material/auto_awesome:", key="val_submit_btn")

with col_output:
    with st.container(border=True):
        st.subheader("Valuation summary")
        if predict_btn:
            payload = {
                "City": selected_city,
                "Location": selected_location,
                "Area": area,
                "No. of Bedrooms": bedrooms,
                "Resale": resale,
                **amenity_inputs,
            }
            try:
                with st.spinner("Running ML pipeline and SHAP attribution..."):
                    res = predictor.predict(payload)
                    shap_exp = explain_single_prediction(predictor.pipeline, res["input_df"], top_n=10)
                    st.session_state["latest_prediction"] = res
                    st.session_state["latest_shap"] = shap_exp
                    save_prediction(session_id, res, model_version=metadata.get("model_version", "2.0.0"))
                st.toast("Valuation saved to your session history.", icon=":material/check_circle:")
            except ValueError as exc:
                st.error(f"Validation failed: {exc}", icon=":material/error:")

        active_res = st.session_state.get("latest_prediction")
        active_shap = st.session_state.get("latest_shap")

        if active_res:
            val_in = active_res["validated_input"]
            k1, k2 = st.columns(2)
            k1.metric("Estimated Price", active_res["formatted_price"], border=True)
            k2.metric("Price / Sq.Ft.", f"INR {active_res['estimated_price_per_sqft']:,.0f}", border=True)

            k3, k4 = st.columns(2)
            k3.metric("Model Algorithm", active_res["model_algorithm"], border=True)
            k4.metric("Reliability Indicator", active_res["reliability_tier"], border=True)
            st.caption(active_res["reliability_note"])

            interval = active_res.get("prediction_interval")
            if interval:
                st.info(
                    f"**Statistical 80% Historical Error Interval:** {interval['low_formatted']} to {interval['high_formatted']}  \n"
                    f"*(Calibrated from out-of-fold validation residuals for {val_in['City']}; NOT a guaranteed market price range.)*",
                    icon=":material/analytics:",
                )

            with st.container(border=True):
                st.markdown(
                    f"**Property Summary:** {val_in['City']} — {val_in['Location']} | "
                    f"{val_in['Area']:,.0f} sq. ft. | {val_in['No. of Bedrooms']} BHK | "
                    f"{'Resale' if val_in['Resale'] == 1 else 'New Property'} | "
                    f"Furnishing: {active_res['furnishing_proxy']}"
                )

            if active_shap and active_shap.get("supported"):
                st.markdown("#### Key factors influencing this estimate (SHAP)")
                for bullet in active_shap.get("narrative", []):
                    st.markdown(f"- {bullet}")

                cdf = active_shap["contributions"].sort_values("SHAP_Value", ascending=True)
                colors = ["#10B981" if v > 0 else "#EF4444" for v in cdf["SHAP_Value"]]
                fig = go.Figure(
                    go.Bar(
                        x=cdf["SHAP_Value"],
                        y=cdf["Feature_Label"],
                        orientation="h",
                        marker_color=colors,
                    )
                )
                fig.update_layout(
                    title="Local SHAP Feature Contributions (Log-Price Space)",
                    xaxis_title="SHAP Contribution",
                    yaxis_title="",
                )
                st.plotly_chart(
                    style_plotly_figure(fig, height=340),
                    width="stretch",
                    alt="Horizontal bar chart of SHAP feature contributions increasing or decreasing the valuation",
                )

            pdf_bytes = generate_valuation_pdf_bytes(active_res, metadata, active_shap)
            st.download_button(
                "Download PDF Valuation Report",
                data=pdf_bytes,
                file_name=f"EstateIQ_{val_in['City']}_{val_in['No. of Bedrooms']}BHK_Valuation.pdf".replace(" ", "_"),
                mime="application/pdf",
                icon=":material/picture_as_pdf:",
                width="stretch",
            )
        else:
            st.info("Configure property characteristics on the left and click **Generate Valuation**.", icon=":material/info:")

render_valuation_disclaimer()
