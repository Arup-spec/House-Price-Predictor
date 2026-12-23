"""Page 3: Side-by-Side Property Comparison Tool (2 or 3 Properties)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import AMENITY_MISSING_SENTINEL
from src.ui_helpers import (
    ensure_session_defaults,
    get_predictor,
    render_valuation_disclaimer,
    style_plotly_figure,
)

ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata
cities = metadata.get("supported_cities", ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai", "Kolkata"])
city_locations = metadata.get("city_locations", {})

st.title("Property Comparison Tool", icon=":material/compare:")
st.caption("Evaluate 2 or 3 residential properties side by side with independent inputs and live ML estimates.")

n_props = st.segmented_control(
    "Number of properties to compare",
    options=[2, 3],
    default=2,
    key="cmp_count",
)
n_props = int(n_props or 2)

defaults = [
    {"City": "Mumbai", "Location": "Andheri West", "Area": 1150, "BHK": 2, "Resale": "Resale"},
    {"City": "Bangalore", "Location": "Whitefield", "Area": 1450, "BHK": 3, "Resale": "New Property"},
    {"City": "Hyderabad", "Location": "Kondapur", "Area": 1600, "BHK": 3, "Resale": "New Property"},
]

cols = st.columns(n_props, gap="medium")
inputs_list: List[Dict[str, Any]] = []

for i in range(n_props):
    d = defaults[i]
    with cols[i]:
        with st.container(border=True):
            st.subheader(f"Property {i + 1}")
            c_idx = cities.index(d["City"]) if d["City"] in cities else 0
            city = st.selectbox("City", options=cities, index=c_idx, key=f"cmp_city_{i}")
            locs = city_locations.get(city, ["Central"])
            l_idx = locs.index(d["Location"]) if d["Location"] in locs else 0
            loc = st.selectbox("Locality", options=locs, index=l_idx, key=f"cmp_loc_{i}")
            area = st.number_input("Area (sq. ft.)", min_value=100, max_value=50000, value=d["Area"], step=50, key=f"cmp_area_{i}")
            bhk = st.number_input("Bedrooms (BHK)", min_value=1, max_value=15, value=d["BHK"], step=1, key=f"cmp_bhk_{i}")
            sale = st.segmented_control("Sale type", options=["New Property", "Resale"], default=d["Resale"], key=f"cmp_sale_{i}")
            amenities = st.pills(
                "Key amenities",
                options=["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium", "SwimmingPool"],
                selection_mode="multi",
                default=["CarParking", "LiftAvailable"],
                key=f"cmp_am_{i}",
            )
            payload: Dict[str, Any] = {
                "City": city,
                "Location": loc,
                "Area": area,
                "No. of Bedrooms": bhk,
                "Resale": 1 if sale == "Resale" else 0,
            }
            if amenities:
                for am in ["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium", "SwimmingPool"]:
                    payload[am] = 1 if am in amenities else 0
            else:
                payload["CarParking"] = AMENITY_MISSING_SENTINEL

            inputs_list.append({"label": f"Property {i + 1} ({city})", "amenities": amenities or [], "payload": payload})

if st.button("Compare Properties", type="primary", width="stretch", icon=":material/balance:", key="cmp_run_btn"):
    rows = []
    for item in inputs_list:
        res = predictor.predict(item["payload"])
        v = res["validated_input"]
        rows.append(
            {
                "Property": item["label"],
                "City": v["City"],
                "Locality": v["Location"],
                "Sale_Type": "Resale" if v["Resale"] == 1 else "New Property",
                "Area_SqFt": v["Area"],
                "BHK": v["No. of Bedrooms"],
                "Amenities": ", ".join(item["amenities"]) if item["amenities"] else "Undisclosed",
                "Est_Price_INR": res["predicted_price_inr"],
                "Est_Price_Lakhs": res["predicted_price_lakhs"],
                "Formatted_Price": res["formatted_price"],
                "Est_Price_Per_SqFt": res["estimated_price_per_sqft"],
                "Reliability": res["reliability_tier"],
                "Model": res["model_algorithm"],
            }
        )
    st.session_state["cmp_results"] = pd.DataFrame(rows)

cmp_df = st.session_state.get("cmp_results")
if isinstance(cmp_df, pd.DataFrame) and not cmp_df.empty:
    cheapest = cmp_df.loc[cmp_df["Est_Price_INR"].idxmin()]
    best_pps = cmp_df.loc[cmp_df["Est_Price_Per_SqFt"].idxmin()]
    largest = cmp_df.loc[cmp_df["Area_SqFt"].idxmax()]

    h1, h2, h3 = st.columns(3)
    h1.metric("Lowest Estimated Price", cheapest["Formatted_Price"], delta=cheapest["Property"], delta_color="off", border=True)
    h2.metric("Lowest Price / Sq.Ft.", f"INR {best_pps['Est_Price_Per_SqFt']:,.0f}", delta=best_pps["Property"], delta_color="off", border=True)
    h3.metric("Largest Property", f"{largest['Area_SqFt']:,.0f} sq. ft.", delta=largest["Property"], delta_color="off", border=True)

    st.info(
        "Note: The lowest estimated price or lowest price/sq. ft. is NOT automatically the best investment — "
        "always weigh micro-location demand, rental potential, liquidity, and structural condition.",
        icon=":material/info:",
    )

    st.dataframe(
        cmp_df[
            [
                "Property",
                "Locality",
                "Sale_Type",
                "Area_SqFt",
                "BHK",
                "Formatted_Price",
                "Est_Price_Per_SqFt",
                "Amenities",
                "Reliability",
                "Model",
            ]
        ],
        width="stretch",
        hide_index=True,
        alt="Side-by-side comparison table of estimated prices, price per square foot, and attributes",
    )

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        fig_p = px.bar(
            cmp_df,
            x="Property",
            y="Est_Price_Lakhs",
            color="Property",
            text="Formatted_Price",
            title="Estimated Selling Price Comparison (INR Lakhs)",
        )
        fig_p.update_layout(showlegend=False)
        st.plotly_chart(
            style_plotly_figure(fig_p, 360),
            width="stretch",
            alt="Bar chart comparing estimated prices across the selected properties",
        )
    with ch2:
        fig_pps = px.bar(
            cmp_df,
            x="Property",
            y="Est_Price_Per_SqFt",
            color="Property",
            title="Estimated Price per Sq.Ft. Comparison (INR/sq. ft.)",
        )
        fig_pps.update_layout(showlegend=False)
        st.plotly_chart(
            style_plotly_figure(fig_pps, 360),
            width="stretch",
            alt="Bar chart comparing estimated price per square foot across the selected properties",
        )

render_valuation_disclaimer()
