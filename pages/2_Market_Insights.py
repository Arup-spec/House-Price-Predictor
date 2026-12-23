"""Page 2: Real Estate Market Insights & Locality Price Heatmap."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.market_analysis import (
    compute_city_summary,
    compute_locality_bhk_heatmap,
    compute_locality_rankings,
    filter_market_dataframe,
)
from src.ui_helpers import (
    ensure_session_defaults,
    get_market_data,
    style_plotly_figure,
)

ensure_session_defaults()
market_df, market_meta = get_market_data()

st.title("Real Estate Market Insights", icon=":material/query_stats:")
st.caption(
    f"Historical listing analytics across {market_meta['clean_rows']:,} deduplicated records "
    f"(source file timestamp: {market_meta['dataset_modified_utc']}). "
    "These are historical dataset figures, not live asking prices."
)

# Interactive Filters
with st.container(border=True):
    st.subheader("Filter historical market listings")
    all_cities = sorted(market_df["City"].unique().tolist())
    f1, f2, f3 = st.columns([1.3, 1.3, 1.0])
    sel_cities = f1.multiselect("Cities", options=all_cities, default=all_cities, key="mkt_cities")

    avail_locs = sorted(
        market_df[market_df["City"].isin(sel_cities or all_cities)]["Location"].unique().tolist()
    )
    sel_locs = f2.multiselect("Localities (optional)", options=avail_locs, default=[], key="mkt_locs")
    sel_sale = f3.multiselect(
        "Sale type",
        options=["New Property", "Resale"],
        default=["New Property", "Resale"],
        key="mkt_sale",
    )

    f4, f5 = st.columns([1.0, 1.5])
    bhk_opts = sorted(market_df["No. of Bedrooms"].unique().tolist())
    sel_bhk = f4.multiselect("Bedrooms (BHK)", options=bhk_opts, default=[1, 2, 3, 4], key="mkt_bhk")

    max_p = float(min(market_df["PriceLakhs"].quantile(0.995), 2500.0))
    price_range = f5.slider(
        "Price range (INR Lakhs)",
        min_value=float(market_df["PriceLakhs"].min()),
        max_value=max_p,
        value=(float(market_df["PriceLakhs"].min()), max_p),
        key="mkt_price_range",
    )

filtered_df = filter_market_dataframe(
    market_df,
    cities=sel_cities,
    localities=sel_locs,
    bhk_list=sel_bhk,
    sale_types=sel_sale,
    price_range_lakhs=price_range,
)

if filtered_df.empty:
    st.warning("No historical listings match the selected filter combination. Widen your filters.")
    st.stop()

# KPI Summary Row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Listings", f"{len(filtered_df):,}", border=True)
m2.metric("Median Price", f"INR {filtered_df['PriceLakhs'].median():.1f} L", border=True)
m3.metric("Average Price", f"INR {filtered_df['PriceLakhs'].mean():.1f} L", border=True)
m4.metric("Median Price / Sq.Ft.", f"INR {filtered_df['PricePerSqFt'].median():,.0f}", border=True)

# 1. City-wise Average & Median Price + Listing Counts
city_sum = compute_city_summary(filtered_df)
c1, c2 = st.columns(2, gap="large")
with c1:
    city_melt = city_sum.melt(
        id_vars="City",
        value_vars=["Median_Price_Lakhs", "Avg_Price_Lakhs"],
        var_name="Metric",
        value_name="INR_Lakhs",
    )
    fig_city = px.bar(
        city_melt,
        x="City",
        y="INR_Lakhs",
        color="Metric",
        barmode="group",
        title="Average vs. Median Property Price by City (Historical)",
        labels={"INR_Lakhs": "Price (INR Lakhs)"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_city, 380),
        width="stretch",
        alt="Grouped bar chart comparing historical median and average prices across filtered cities",
    )

with c2:
    fig_cnt = px.bar(
        city_sum.sort_values("Listings", ascending=True),
        x="Listings",
        y="City",
        orientation="h",
        title="Listing Volume by City",
        text="Listings",
    )
    st.plotly_chart(
        style_plotly_figure(fig_cnt, 380),
        width="stretch",
        alt="Horizontal bar chart of historical listing counts per city",
    )

# 2. Expensive vs Affordable Localities & Price/SqFt
st.subheader("Top Expensive & Affordable Localities")
min_loc_cnt = st.slider("Minimum listings per locality for stability", 3, 50, 10, key="mkt_min_loc")
loc_rank = compute_locality_rankings(filtered_df, min_listings=min_loc_cnt)

l1, l2 = st.columns(2, gap="large")
with l1:
    top_exp = loc_rank.nlargest(12, "Median_Price_Lakhs").sort_values("Median_Price_Lakhs", ascending=True)
    fig_exp = px.bar(
        top_exp,
        x="Median_Price_Lakhs",
        y="CityLocation",
        orientation="h",
        color="Avg_Price_Per_SqFt",
        title=f"Most Expensive Localities (min {min_loc_cnt} listings)",
        labels={"Median_Price_Lakhs": "Median Price (Lakhs)", "CityLocation": "Locality"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_exp, 420),
        width="stretch",
        alt="Top expensive localities ranked by historical median price",
    )

with l2:
    top_aff = loc_rank.nsmallest(12, "Median_Price_Lakhs").sort_values("Median_Price_Lakhs", ascending=False)
    fig_aff = px.bar(
        top_aff,
        x="Median_Price_Lakhs",
        y="CityLocation",
        orientation="h",
        color="Avg_Price_Per_SqFt",
        title=f"Most Affordable Localities (min {min_loc_cnt} listings)",
        labels={"Median_Price_Lakhs": "Median Price (Lakhs)", "CityLocation": "Locality"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_aff, 420),
        width="stretch",
        alt="Most affordable localities ranked by historical median price",
    )

# 3. Locality Price Heatmap (No fake lat/lon coordinates)
st.subheader("Locality Price Heatmap (City × Locality × BHK)")
st.caption(
    "This dataset does not contain verified latitude/longitude coordinates; therefore EstateIQ renders a "
    "data-grounded Locality × BHK median price matrix and ranked price/sq. ft. table instead of a synthetic map."
)
hm_city = st.selectbox("Select city for Locality × BHK heatmap", options=sorted(filtered_df["City"].unique()), key="mkt_hm_city")
hm_matrix = compute_locality_bhk_heatmap(filtered_df, hm_city, top_n_localities=18, min_listings=5)
if not hm_matrix.empty:
    fig_hm = px.imshow(
        hm_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title=f"Median Price (INR Lakhs) Across Top {hm_city} Localities by BHK",
        labels={"color": "Median Lakhs"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_hm, 500),
        width="stretch",
        alt=f"Heatmap of median property prices in {hm_city} across localities and bedroom counts",
    )

# 4. Distributions & Correlations
st.subheader("Distributions & Feature Correlations")
d1, d2 = st.columns(2, gap="large")
with d1:
    fig_hist = px.histogram(
        filtered_df,
        x="PriceLakhs",
        nbins=50,
        title="Property Price Distribution (INR Lakhs)",
        labels={"PriceLakhs": "Price (INR Lakhs)"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_hist, 360),
        width="stretch",
        alt="Histogram of historical property prices in INR Lakhs",
    )

with d2:
    fig_bhk = px.box(
        filtered_df[filtered_df["No. of Bedrooms"] <= 6],
        x="No. of Bedrooms",
        y="PriceLakhs",
        log_y=True,
        title="BHK-wise Price Distribution (Log Scale)",
        labels={"PriceLakhs": "Price (Lakhs, log)"},
    )
    st.plotly_chart(
        style_plotly_figure(fig_bhk, 360),
        width="stretch",
        alt="Box plot of property price distributions across 1 to 6 BHK configurations",
    )

d3, d4 = st.columns(2, gap="large")
with d3:
    furn_counts = filtered_df["FurnishingProxy"].value_counts().reset_index()
    furn_counts.columns = ["FurnishingProxy", "Listings"]
    fig_furn = px.bar(
        furn_counts,
        x="FurnishingProxy",
        y="Listings",
        color="FurnishingProxy",
        title="Furnishing Proxy Distribution (Derived from 10 Appliance Indicators)",
    )
    fig_furn.update_layout(showlegend=False)
    st.plotly_chart(
        style_plotly_figure(fig_furn, 350),
        width="stretch",
        alt="Bar chart showing furnishing proxy counts derived from disclosed appliance indicators",
    )

with d4:
    sale_counts = filtered_df["SaleType"].value_counts().reset_index()
    sale_counts.columns = ["SaleType", "Listings"]
    fig_sale = px.pie(
        sale_counts,
        names="SaleType",
        values="Listings",
        hole=0.45,
        title="New Property vs. Resale Split",
    )
    st.plotly_chart(
        style_plotly_figure(fig_sale, 350),
        width="stretch",
        alt="Donut chart showing share of New Property vs Resale listings",
    )

corr_cols = [c for c in ["PriceLakhs", "Area", "No. of Bedrooms", "Resale", "AmenityCount", "PricePerSqFt"] if c in filtered_df.columns]
corr_mat = filtered_df[corr_cols].corr().round(2)
fig_corr = px.imshow(
    corr_mat,
    text_auto=True,
    zmin=-1,
    zmax=1,
    color_continuous_scale="RdBu",
    title="Historical Numeric Correlation Matrix",
)
st.plotly_chart(
    style_plotly_figure(fig_corr, 420),
    width="stretch",
    alt="Correlation heatmap across price, area, bedrooms, resale status, and disclosed amenity count",
)
