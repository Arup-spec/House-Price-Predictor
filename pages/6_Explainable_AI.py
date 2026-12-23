"""Page 6: Explainable AI (SHAP) & Interactive What-If Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import AMENITY_MISSING_SENTINEL
from src.explainability import explain_single_prediction
from src.ui_helpers import (
    ensure_session_defaults,
    get_global_shap_data,
    get_predictor,
    style_plotly_figure,
)

ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata
cities = metadata.get("supported_cities", ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai", "Kolkata"])
city_locations = metadata.get("city_locations", {})

st.title("Explainable AI (SHAP) & What-If Studio", icon=":material/psychology:")
st.caption(
    "Understand global and local model decisions using real SHAP attributions and test how property "
    "attribute changes shift predicted estimates under the identical ML pipeline."
)

tab_global, tab_local, tab_whatif = st.tabs(
    [
        "Global SHAP Summary",
        "Individual SHAP Explanation",
        "Interactive What-If Analysis",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Global SHAP Summary
# ---------------------------------------------------------------------------
with tab_global:
    with st.spinner("Computing SHAP summary across sample properties..."):
        global_shap = get_global_shap_data(max_samples=220)

    if global_shap.get("supported"):
        st.caption(
            f"Computed via `{global_shap['explainer_type']}` across "
            f"**{global_shap['sample_size']}** real deduplicated historical listings."
        )
        sum_df = global_shap["summary_df"].head(15).sort_values("Mean_Abs_SHAP", ascending=True)
        fig_bar = px.bar(
            sum_df,
            x="Mean_Abs_SHAP",
            y="Feature_Label",
            orientation="h",
            title="Top 15 Global Feature Importances (Mean |SHAP| in Log-Price Space)",
            labels={"Mean_Abs_SHAP": "Mean |SHAP|", "Feature_Label": "Feature"},
        )
        st.plotly_chart(
            style_plotly_figure(fig_bar, 460),
            width="stretch",
            alt="Global SHAP importance bar chart ranked by mean absolute SHAP value",
        )

        # Plotly Beeswarm-style SHAP Summary Plot for top 10 features
        top_feats = global_shap["summary_df"].head(10)["Feature"].tolist()
        top_labels = global_shap["summary_df"].head(10)["Feature_Label"].tolist()
        feat_names = global_shap["feature_names"]
        sv_mat = global_shap["shap_matrix"]
        fx_mat = global_shap["feature_matrix"]

        bee_rows = []
        rng = np.random.default_rng(42)
        for fname, flabel in zip(top_feats, top_labels):
            j = feat_names.index(fname)
            vals = fx_mat[:, j]
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
            norm_vals = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(vals)
            for s_val, n_val in zip(sv_mat[:, j], norm_vals):
                bee_rows.append(
                    {
                        "Feature": flabel,
                        "SHAP_Value": float(s_val),
                        "Normalized_Feature_Value": float(n_val),
                        "Jitter": float(rng.uniform(-0.18, 0.18)),
                    }
                )
        bee_df = pd.DataFrame(bee_rows)
        fig_bee = px.scatter(
            bee_df,
            x="SHAP_Value",
            y="Feature",
            color="Normalized_Feature_Value",
            color_continuous_scale="RdBu_r",
            opacity=0.65,
            title="SHAP Summary Distribution (Top 10 Features — Red = High Feature Value, Blue = Low)",
            labels={"SHAP_Value": "SHAP Impact on log1p(Price)", "Normalized_Feature_Value": "Feature Level"},
        )
        fig_bee.update_yaxes(categoryorder="array", categoryarray=list(reversed(top_labels)))
        fig_bee.add_vline(x=0, line_dash="dash", line_color="#64748b")
        st.plotly_chart(
            style_plotly_figure(fig_bee, 470),
            width="stretch",
            alt="SHAP summary plot illustrating positive and negative log-price impacts by feature value",
        )
    else:
        st.warning(global_shap.get("reason", "SHAP global summary is unavailable for this model."))

# ---------------------------------------------------------------------------
# Tab 2: Individual SHAP Explanation
# ---------------------------------------------------------------------------
with tab_local:
    active_res = st.session_state.get("latest_prediction")
    if active_res is None:
        st.info("Showing a sample valuation below; run a custom estimate on **Property Valuation** to inspect your own.", icon=":material/info:")
        active_res = predictor.predict(
            {
                "City": "Bangalore",
                "Location": "Whitefield",
                "Area": 1450,
                "No. of Bedrooms": 3,
                "Resale": 0,
                "CarParking": 1,
                "PowerBackup": 1,
            }
        )

    v = active_res["validated_input"]
    st.markdown(
        f"**Explaining Estimate:** {active_res['formatted_price']} for "
        f"**{v['City']} — {v['Location']}** ({v['Area']:,.0f} sq. ft., {v['No. of Bedrooms']} BHK)"
    )
    local_exp = explain_single_prediction(predictor.pipeline, active_res["input_df"], top_n=12)
    if local_exp.get("supported"):
        for msg in local_exp["narrative"]:
            st.markdown(f"- {msg}")

        cdf = local_exp["contributions"].sort_values("SHAP_Value", ascending=True)
        fig_loc = go.Figure(
            go.Bar(
                x=cdf["SHAP_Value"],
                y=cdf["Feature_Label"],
                orientation="h",
                marker_color=["#10B981" if val > 0 else "#EF4444" for val in cdf["SHAP_Value"]],
                text=[f"{p:+.1f}%" if p is not None else "" for p in cdf["Approx_Impact_Pct"]],
                textposition="outside",
            )
        )
        fig_loc.update_layout(
            title=f"Local Attribution ({local_exp['explainer_type']})",
            xaxis_title="SHAP Contribution (Log-Price Space)",
        )
        st.plotly_chart(
            style_plotly_figure(fig_loc, 430),
            width="stretch",
            alt="Individual property SHAP explanation showing positive and negative feature drivers",
        )
        st.dataframe(
            local_exp["contributions"][["Feature_Label", "SHAP_Value", "Approx_Impact_Pct", "Direction"]],
            width="stretch",
            hide_index=True,
            alt="Table of local SHAP feature contributions for the selected property",
        )
    else:
        st.warning(local_exp.get("reason", "Local SHAP explanation unavailable."))

# ---------------------------------------------------------------------------
# Tab 3: Interactive What-If Analysis
# ---------------------------------------------------------------------------
with tab_whatif:
    st.subheader("Compare Baseline vs. Modified Property Scenario")
    st.caption(
        "Notice: What-If comparisons measure how the statistical model's prediction changes across "
        "inputs; they do NOT establish a causal effect on real-world market prices."
    )

    c_base, c_mod = st.columns(2, gap="large")
    with c_base:
        with st.container(border=True):
            st.markdown("#### Baseline Property")
            b_city = st.selectbox("City (Baseline)", options=cities, index=0, key="wi_b_city")
            b_locs = city_locations.get(b_city, ["Central"])
            b_loc = st.selectbox("Locality (Baseline)", options=b_locs, key="wi_b_loc")
            b_area = st.number_input("Area sq. ft. (Baseline)", 100, 50000, 1200, 50, key="wi_b_area")
            b_bhk = st.number_input("BHK (Baseline)", 1, 15, 2, 1, key="wi_b_bhk")
            b_sale = st.segmented_control("Sale Type (Baseline)", ["New Property", "Resale"], default="New Property", key="wi_b_sale")
            b_am = st.pills(
                "Amenities (Baseline)",
                ["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium", "SwimmingPool"],
                selection_mode="multi",
                default=["CarParking"],
                key="wi_b_am",
            )

    with c_mod:
        with st.container(border=True):
            st.markdown("#### Modified Scenario")
            m_city = st.selectbox("City (Modified)", options=cities, index=cities.index(b_city), key="wi_m_city")
            m_locs = city_locations.get(m_city, ["Central"])
            m_loc_idx = m_locs.index(b_loc) if b_loc in m_locs else 0
            m_loc = st.selectbox("Locality (Modified)", options=m_locs, index=m_loc_idx, key="wi_m_loc")
            m_area = st.number_input("Area sq. ft. (Modified)", 100, 50000, int(b_area) + 300, 50, key="wi_m_area")
            m_bhk = st.number_input("BHK (Modified)", 1, 15, min(15, int(b_bhk) + 1), 1, key="wi_m_bhk")
            m_sale = st.segmented_control("Sale Type (Modified)", ["New Property", "Resale"], default=b_sale or "New Property", key="wi_m_sale")
            m_am = st.pills(
                "Amenities (Modified)",
                ["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium", "SwimmingPool"],
                selection_mode="multi",
                default=["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium"],
                key="wi_m_am",
            )

    def _build_wi_payload(city: str, loc: str, area: int, bhk: int, sale: str | None, am_list: list[str] | None) -> dict:
        p = {
            "City": city,
            "Location": loc,
            "Area": area,
            "No. of Bedrooms": bhk,
            "Resale": 1 if sale == "Resale" else 0,
        }
        if am_list:
            for am in ["CarParking", "LiftAvailable", "PowerBackup", "Gymnasium", "SwimmingPool"]:
                p[am] = 1 if am in am_list else 0
        else:
            p["CarParking"] = AMENITY_MISSING_SENTINEL
        return p

    base_payload = _build_wi_payload(b_city, b_loc, int(b_area), int(b_bhk), b_sale, b_am)
    mod_payload = _build_wi_payload(m_city, m_loc, int(m_area), int(m_bhk), m_sale, m_am)

    wi = predictor.predict_what_if(base_payload, mod_payload)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Baseline Estimate", wi["baseline"]["formatted_price"], border=True)
    r2.metric("Updated Estimate", wi["modified"]["formatted_price"], border=True)
    r3.metric("Absolute Change", f"{wi['abs_diff_lakhs']:+,.2f} L", border=True)
    r4.metric("Percentage Change", f"{wi['pct_diff']:+.2f}%", border=True)
