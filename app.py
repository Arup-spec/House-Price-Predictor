"""Editorial House Price Prediction System UI (Streamlit).

Visual design:
1. Full-bleed architectural hero with oversized display typography & pill nav.
2. Editorial split section ("Homes. Prices. Cities. Insights.") with quick search
   and staggered live-predicted property cards.
3. Obsidian dark featured-markets showcase ("01 Mumbai", "02 Bangalore", ...).
4. Golden-hour architectural feature callouts with frosted glassmorphism cards.
5. Full interactive Price Predictor, Apache ECharts Model & Feature Dashboard,
   and Session Prediction History — all powered strictly by `src/predict.py`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import AMENITY_MISSING_SENTINEL, VISUALIZATIONS_DIR
from src.predict import HousePricePredictor, load_comparison_results

st.set_page_config(
    page_title="HousePredict — Indian Residential Property Valuation",
    page_icon=":material/home_work:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_predictor() -> HousePricePredictor:
    """Cache the loaded scikit-learn Pipeline and metadata across reruns."""
    return HousePricePredictor()


@st.cache_data
def get_showcase_valuations() -> List[Dict[str, Any]]:
    """Compute real model valuations for editorial showcase cards (zero fake numbers)."""
    predictor = get_predictor()
    samples = [
        {
            "index": "01",
            "title": "Andheri West Residence",
            "City": "Mumbai",
            "Location": "Andheri West",
            "Area": 1150,
            "No. of Bedrooms": 2,
            "Resale": 1,
            "CarParking": 1,
            "LiftAvailable": 1,
            "24X7Security": 1,
            "Gymnasium": 1,
            "tag": "Mumbai Prime · Resale",
            "image": "app/static/card_residence.jpg",
        },
        {
            "index": "02",
            "title": "Whitefield Sky Villa",
            "City": "Bangalore",
            "Location": "Whitefield",
            "Area": 1450,
            "No. of Bedrooms": 3,
            "Resale": 0,
            "CarParking": 1,
            "PowerBackup": 1,
            "SwimmingPool": 1,
            "tag": "Bangalore Tech · New",
            "image": "app/static/hero_villa.jpg",
        },
        {
            "index": "03",
            "title": "Greater Kailash Suite",
            "City": "Delhi",
            "Location": "Greater Kailash",
            "Area": 2400,
            "No. of Bedrooms": 3,
            "Resale": 1,
            "CarParking": 1,
            "24X7Security": 1,
            "tag": "Delhi South · Luxury",
            "image": "app/static/sunset_home.jpg",
        },
        {
            "index": "04",
            "title": "New Town Courtyard",
            "City": "Kolkata",
            "Location": "New Town",
            "Area": 1050,
            "No. of Bedrooms": 2,
            "Resale": 0,
            "tag": "Kolkata East · New",
            "image": "app/static/card_residence.jpg",
        },
    ]
    enriched: List[Dict[str, Any]] = []
    for item in samples:
        payload = {
            k: v
            for k, v in item.items()
            if k not in {"index", "title", "tag", "image"}
        }
        res = predictor.predict(payload)
        enriched.append({**item, **res})
    return enriched


# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------
if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Showcase & Predict"
if "featured_idx" not in st.session_state:
    st.session_state["featured_idx"] = 0
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "prefill_city" not in st.session_state:
    st.session_state["prefill_city"] = None
if "prefill_location" not in st.session_state:
    st.session_state["prefill_location"] = None
if "prefill_area" not in st.session_state:
    st.session_state["prefill_area"] = None
if "prefill_bhk" not in st.session_state:
    st.session_state["prefill_bhk"] = None

# ---------------------------------------------------------------------------
# Load Backend Predictor & Metadata
# ---------------------------------------------------------------------------
try:
    predictor = get_predictor()
    metadata = predictor.metadata
except FileNotFoundError as exc:
    st.error(str(exc), icon=":material/error:")
    st.info("Run `python -m src.train` in your terminal first to generate model artifacts.")
    st.stop()

# ---------------------------------------------------------------------------
# Scoped Editorial Styling (using .st-key-* selectors & self-contained cards)
# ---------------------------------------------------------------------------
st.html(
    """
<style>
  .hp-hero {
    position: relative;
    width: 100%;
    height: 540px;
    border-radius: 22px;
    overflow: hidden;
    background: linear-gradient(180deg, #1b78d6 0%, #2a88e0 55%, #194d85 100%);
    box-shadow: 0 24px 60px rgba(11, 12, 14, 0.14);
    margin-bottom: 1.25rem;
  }
  .hp-hero img.hp-hero-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 62%;
    z-index: 1;
  }
  .hp-hero-scrim {
    position: absolute;
    inset: 0;
    background: linear-gradient(
      180deg,
      rgba(16, 78, 148, 0.30) 0%,
      rgba(16, 78, 148, 0.05) 45%,
      rgba(10, 14, 22, 0.52) 100%
    );
    z-index: 2;
  }
  .hp-hero-topbar {
    position: relative;
    z-index: 4;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 28px;
  }
  .hp-brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.94);
    color: #0b0c0e;
    font-weight: 800;
    font-size: 0.95rem;
    padding: 8px 16px;
    border-radius: 999px;
    letter-spacing: -0.02em;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
  }
  .hp-nav-glass {
    display: inline-flex;
    gap: 18px;
    align-items: center;
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(12px);
    padding: 8px 20px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    color: #1c222b;
  }
  .hp-cta-pill {
    background: #1a6bff;
    color: #ffffff;
    font-weight: 700;
    font-size: 0.84rem;
    padding: 9px 18px;
    border-radius: 999px;
    box-shadow: 0 6px 18px rgba(26, 107, 255, 0.35);
  }
  .hp-hero-wordmark {
    position: relative;
    z-index: 3;
    text-align: center;
    font-size: clamp(3.4rem, 10vw, 8.2rem);
    font-weight: 800;
    letter-spacing: -0.045em;
    line-height: 0.92;
    color: rgba(255, 255, 255, 0.94);
    margin-top: 6px;
    user-select: none;
    text-shadow: 0 8px 30px rgba(8, 35, 74, 0.18);
  }
  .hp-hero-bottom {
    position: absolute;
    left: 28px;
    right: 28px;
    bottom: 22px;
    z-index: 4;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    color: #ffffff;
  }
  .hp-hero-stats {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }
  .hp-glass-chip {
    background: rgba(15, 23, 42, 0.55);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #ffffff;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
  }
  .hp-hero-caption {
    max-width: 340px;
    text-align: right;
    font-size: 0.85rem;
    line-height: 1.45;
    color: rgba(255, 255, 255, 0.95);
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
  }

  /* Editorial Split Section */
  .hp-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.75rem;
  }
  .hp-display-stack {
    font-size: clamp(2.5rem, 4.4vw, 4.1rem);
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.01;
    color: #0b0c0e;
    margin: 0 0 1rem 0;
  }
  .hp-lead {
    font-size: 0.98rem;
    line-height: 1.6;
    color: #475569;
    max-width: 420px;
    margin-bottom: 1.25rem;
  }
  .hp-card-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    align-items: start;
  }
  .hp-prop-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 12px;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
  }
  .hp-prop-card.staggered {
    margin-top: 22px;
  }
  .hp-prop-card img {
    width: 100%;
    height: 152px;
    object-fit: cover;
    border-radius: 12px;
    display: block;
    margin-bottom: 10px;
  }
  .hp-prop-price {
    font-size: 1.22rem;
    font-weight: 800;
    color: #0b0c0e;
    letter-spacing: -0.02em;
  }
  .hp-prop-loc {
    font-size: 0.84rem;
    color: #475569;
    margin: 2px 0 8px 0;
  }
  .hp-prop-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.76rem;
    color: #64748b;
    padding-top: 8px;
    border-top: 1px solid #f1f5f9;
  }

  /* Obsidian Dark Featured Section */
  .hp-dark-band {
    background: #0b0c0e;
    color: #f8fafc;
    border-radius: 24px;
    padding: 36px 34px;
    margin: 1.2rem 0;
  }
  .hp-dark-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    color: #94a3b8;
    padding-bottom: 20px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    margin-bottom: 12px;
  }
  .hp-dark-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    gap: 16px;
  }
  .hp-dark-row.active {
    background: rgba(255, 255, 255, 0.04);
    border-radius: 14px;
    padding: 18px 16px;
  }
  .hp-dark-num {
    font-size: 0.82rem;
    color: #64748b;
    font-weight: 600;
    min-width: 34px;
  }
  .hp-dark-title {
    font-size: clamp(1.35rem, 2.7vw, 2.35rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #ffffff;
  }
  .hp-dark-pill-wrap {
    display: inline-flex;
    align-items: center;
    gap: 12px;
    background: #17191e;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    padding: 6px 14px 6px 6px;
  }
  .hp-dark-pill-wrap img {
    width: 72px;
    height: 44px;
    object-fit: cover;
    border-radius: 999px;
  }
  .hp-dark-tag {
    font-size: 0.78rem;
    color: #94a3b8;
  }

  /* Sunset Architectural Callout Banner */
  .hp-sunset-box {
    position: relative;
    width: 100%;
    height: 440px;
    border-radius: 24px;
    overflow: hidden;
    margin: 1.2rem 0;
  }
  .hp-sunset-box img.hp-sunset-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    z-index: 1;
  }
  .hp-sunset-scrim {
    position: absolute;
    inset: 0;
    background: linear-gradient(
      180deg,
      rgba(15, 23, 42, 0.48) 0%,
      rgba(15, 23, 42, 0.08) 50%,
      rgba(15, 23, 42, 0.56) 100%
    );
    z-index: 2;
  }
  .hp-sunset-top {
    position: relative;
    z-index: 3;
    display: flex;
    justify-content: space-between;
    padding: 22px 28px;
    color: rgba(255, 255, 255, 0.92);
    font-size: 0.84rem;
    font-weight: 600;
  }
  .hp-glass-grid {
    position: relative;
    z-index: 3;
    display: grid;
    grid-template-columns: repeat(2, minmax(220px, 280px));
    justify-content: space-between;
    gap: 110px 24px;
    padding: 24px 36px;
  }
  .hp-glass-card {
    background: rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.30);
    border-radius: 16px;
    padding: 12px 16px;
    color: #ffffff;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
  }
  .hp-glass-card h4 {
    margin: 0 0 4px 0;
    font-size: 0.90rem;
    font-weight: 700;
    color: #ffffff;
  }
  .hp-glass-card p {
    margin: 0;
    font-size: 0.78rem;
    line-height: 1.4;
    color: rgba(255, 255, 255, 0.90);
  }

  /* Targeted native container polish */
  .st-key-nav_bar {
    margin-bottom: 0.5rem;
  }
  .st-key-predictor_panel, .st-key-result_panel {
    background: #ffffff;
    border-radius: 18px;
    padding: 1.25rem;
  }
  @media (max-width: 900px) {
    .hp-hero { height: 420px; }
    .hp-card-grid { grid-template-columns: 1fr; }
    .hp-prop-card.staggered { margin-top: 0; }
    .hp-glass-grid { grid-template-columns: 1fr; gap: 12px; padding: 16px; }
    .hp-sunset-box { height: auto; min-height: 440px; }
  }
</style>
"""
)

# ---------------------------------------------------------------------------
# 1. Full-Bleed Architectural Hero Banner
# ---------------------------------------------------------------------------
best_algo = metadata.get("selected_algorithm", "Gradient Boosting")
eval_metrics = metadata.get("evaluation_metrics", {})
medae_l = eval_metrics.get("test_medae_lakhs", 0.0)
log_r2 = eval_metrics.get("test_log10_r2", 0.0)

st.html(
    f"""
<section class="hp-hero" aria-label="HousePredict editorial showcase hero">
  <img class="hp-hero-bg" src="app/static/hero_villa.jpg" alt="Modern glass residential villa under clear blue sky" />
  <div class="hp-hero-scrim"></div>
  <div class="hp-hero-topbar">
    <div class="hp-brand-pill">HousePredict</div>
    <div class="hp-nav-glass">
      <span>6 Indian Metros</span>
      <span>·</span>
      <span>29,135 Unique Listings</span>
      <span>·</span>
      <span>{best_algo}</span>
    </div>
    <div class="hp-cta-pill">ML Valuation Engine</div>
  </div>
  <div class="hp-hero-wordmark">HousePredict</div>
  <div class="hp-hero-bottom">
    <div class="hp-hero-stats">
      <span class="hp-glass-chip">Median Error: INR {medae_l:.1f} L</span>
      <span class="hp-glass-chip">Log10-R²: {log_r2:.3f}</span>
      <span class="hp-glass-chip">Leak-Free Pipeline</span>
    </div>
    <div class="hp-hero-caption">
      Real-world residential property valuation across Mumbai, Bangalore, Delhi,
      Hyderabad, Chennai, and Kolkata — trained on verified listings.
    </div>
  </div>
</section>
"""
)

# ---------------------------------------------------------------------------
# Primary Navigation Pills (Native Streamlit Segmented Control)
# ---------------------------------------------------------------------------
nav_options = [
    "Showcase & Predict",
    "Price Predictor",
    "Model Dashboard",
    "Prediction History",
]
active_view = st.segmented_control(
    "Workspace view",
    options=nav_options,
    key="active_view",
    label_visibility="collapsed",
)
if active_view is None:
    active_view = "Showcase & Predict"

showcase_items = get_showcase_valuations()
cities = metadata.get("supported_cities", ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai", "Kolkata"])
city_locations = metadata.get("city_locations", {})

# ---------------------------------------------------------------------------
# VIEW A: Editorial Showcase + Quick Valuation + Dark Markets + Sunset Callouts
# ---------------------------------------------------------------------------
if active_view == "Showcase & Predict":
    # Editorial Split Section ("Homes. Prices. Cities. Insights.")
    col_left, col_right = st.columns([1.0, 1.15], gap="large", vertical_alignment="center")

    with col_left:
        st.html(
            """
<div>
  <div class="hp-kicker">AI REAL ESTATE INTELLIGENCE</div>
  <h1 class="hp-display-stack">Homes.<br/>Prices.<br/>Cities.<br/>Insights.</h1>
  <p class="hp-lead">
    Explore instant property valuations backed by cross-validated Gradient Boosting,
    city-scoped locality encoding, and full transparency into every prediction.
  </p>
</div>
"""
        )
        with st.container(border=True, key="quick_lookup_box"):
            q1, q2 = st.columns([1, 1.3])
            quick_city = q1.selectbox("City", options=cities, key="quick_city")
            quick_loc_options = city_locations.get(quick_city, ["Central"])
            quick_loc = q2.selectbox("Locality", options=quick_loc_options, key="quick_loc")
            q3, q4, q5 = st.columns([1, 1, 1.1], vertical_alignment="bottom")
            quick_area = q3.number_input("Area (sqft)", min_value=200, max_value=15000, value=1200, step=50, key="quick_area")
            quick_bhk = q4.number_input("BHK", min_value=1, max_value=9, value=2, step=1, key="quick_bhk")
            if q5.button("Estimate Price", type="primary", width="stretch", key="quick_btn"):
                quick_res = predictor.predict(
                    {
                        "City": quick_city,
                        "Location": quick_loc,
                        "Area": quick_area,
                        "No. of Bedrooms": quick_bhk,
                    }
                )
                st.success(
                    f"**{quick_res['formatted_price']}** · ~INR {quick_res['estimated_price_per_sqft']:,.0f}/sqft",
                    title=f"{quick_city} — {quick_loc} ({quick_area:,} sqft, {quick_bhk} BHK)",
                )
                st.session_state["prediction_history"].insert(
                    0,
                    {
                        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "City": quick_city,
                        "Location": quick_loc,
                        "Area_SqFt": quick_area,
                        "BHK": quick_bhk,
                        "Sale_Type": "New Property",
                        "Predicted_Price": quick_res["formatted_price"],
                        "Predicted_INR": quick_res["predicted_price_inr"],
                    },
                )

    with col_right:
        c0, c1, c2 = showcase_items[0], showcase_items[1], showcase_items[2]
        st.html(
            f"""
<div class="hp-card-grid">
  <div class="hp-prop-card">
    <img src="{c0['image']}" alt="{c0['title']}" />
    <div class="hp-prop-price">{c0['formatted_price']}</div>
    <div class="hp-prop-loc">{c0['Location']}, {c0['City']}</div>
    <div class="hp-prop-meta">
      <span>{c0['No. of Bedrooms']} BHK · {c0['Area']:,} sqft</span>
      <span>INR {c0['estimated_price_per_sqft']:,.0f}/sqft</span>
    </div>
  </div>
  <div class="hp-prop-card staggered">
    <img src="{c1['image']}" alt="{c1['title']}" />
    <div class="hp-prop-price">{c1['formatted_price']}</div>
    <div class="hp-prop-loc">{c1['Location']}, {c1['City']}</div>
    <div class="hp-prop-meta">
      <span>{c1['No. of Bedrooms']} BHK · {c1['Area']:,} sqft</span>
      <span>INR {c1['estimated_price_per_sqft']:,.0f}/sqft</span>
    </div>
  </div>
  <div class="hp-prop-card" style="grid-column: span 2; display: grid; grid-template-columns: 180px 1fr; gap: 14px; align-items: center;">
    <img src="{c2['image']}" alt="{c2['title']}" style="height: 112px; margin-bottom: 0;" />
    <div>
      <div class="hp-prop-price">{c2['formatted_price']}</div>
      <div class="hp-prop-loc">{c2['Location']}, {c2['City']}</div>
      <div class="hp-prop-meta">
        <span>{c2['No. of Bedrooms']} BHK · {c2['Area']:,} sqft · Luxury Segment</span>
        <span>INR {c2['estimated_price_per_sqft']:,.0f}/sqft</span>
      </div>
    </div>
  </div>
</div>
"""
        )

    # Dark Obsidian Showcase Section ("/Our Featured Markets")
    featured_idx = st.session_state["featured_idx"]
    rows_html = []
    for idx, item in enumerate(showcase_items):
        is_active = idx == featured_idx
        active_cls = "active" if is_active else ""
        pill_html = (
            f"""
            <div class="hp-dark-pill-wrap">
              <img src="{item['image']}" alt="{item['title']}" />
              <div>
                <div style="font-weight:700; color:#fff; font-size:0.9rem;">{item['formatted_price']}</div>
                <div style="font-size:0.75rem; color:#94a3b8;">{item['No. of Bedrooms']} BHK · {item['Area']:,} sqft · INR {item['estimated_price_per_sqft']:,.0f}/sqft</div>
              </div>
            </div>
            """
            if is_active
            else f'<span class="hp-dark-tag">{item["City"]} · {item["Location"]}</span>'
        )
        rows_html.append(
            f"""
            <div class="hp-dark-row {active_cls}">
              <div style="display:flex; align-items:center; gap:20px;">
                <span class="hp-dark-num">{item['index']}</span>
                <span class="hp-dark-title">{item['title']}</span>
              </div>
              {pill_html}
            </div>
            """
        )

    st.html(
        f"""
<section class="hp-dark-band" aria-label="Featured Indian residential markets">
  <div class="hp-dark-header">
    <span>/ Our Featured Markets</span>
    <span>Live ML Valuations Across 4 Flagship Corridors</span>
  </div>
  {''.join(rows_html)}
</section>
"""
    )

    f_col1, f_col2 = st.columns([2.2, 1], vertical_alignment="center")
    selected_label = f_col1.segmented_control(
        "Inspect featured market",
        options=[f"{it['index']} · {it['title']}" for it in showcase_items],
        default=f"{showcase_items[featured_idx]['index']} · {showcase_items[featured_idx]['title']}",
        key="featured_selector",
        label_visibility="collapsed",
    )
    if selected_label:
        new_idx = next(
            (i for i, it in enumerate(showcase_items) if f"{it['index']} · {it['title']}" == selected_label),
            0,
        )
        if new_idx != st.session_state["featured_idx"]:
            st.session_state["featured_idx"] = new_idx
            st.rerun()

    if f_col2.button(
        "Load Active Market into Predictor",
        type="primary",
        width="stretch",
        icon=":material/arrow_forward:",
        key="load_market_btn",
    ):
        chosen = showcase_items[st.session_state["featured_idx"]]
        st.session_state["prefill_city"] = chosen["City"]
        st.session_state["prefill_location"] = chosen["Location"]
        st.session_state["prefill_area"] = chosen["Area"]
        st.session_state["prefill_bhk"] = chosen["No. of Bedrooms"]
        st.session_state["active_view"] = "Price Predictor"
        st.rerun()

    # Golden-Hour Sunset Callout Section ("/What Drives Property Value")
    st.html(
        """
<section class="hp-sunset-box" aria-label="Key property valuation drivers">
  <img class="hp-sunset-bg" src="app/static/sunset_home.jpg" alt="Modern home glowing at sunset against twilight hills" />
  <div class="hp-sunset-scrim"></div>
  <div class="hp-sunset-top">
    <span>/ What Drives Valuation</span>
    <span>Gradient Boosting Feature Signals</span>
  </div>
  <div class="hp-glass-grid">
    <div class="hp-glass-card">
      <h4>Area &amp; Layout Efficiency</h4>
      <p>Total Area (29.7% importance) and engineered AreaPerBedroom (7.9%) anchor base price scaling.</p>
    </div>
    <div class="hp-glass-card">
      <h4>City &amp; Micro-Locality</h4>
      <p>City-scoped CityLocation pairs prevent cross-city collisions across 1,790 Indian neighborhoods.</p>
    </div>
    <div class="hp-glass-card">
      <h4>MNAR Amenity Signal</h4>
      <p>Sentinel 9 decoding + AmenitiesDisclosed flag (3.3%) preserves real portal disclosure patterns.</p>
    </div>
    <div class="hp-glass-card">
      <h4>Parking, Power &amp; Lifestyle</h4>
      <p>Gas connection, PowerBackup, Gymnasium, and SportsFacility refine premium property estimates.</p>
    </div>
  </div>
</section>
"""
    )

# ---------------------------------------------------------------------------
# VIEW B: Full Interactive Price Predictor Studio
# ---------------------------------------------------------------------------
if active_view in ("Showcase & Predict", "Price Predictor"):
    st.space("small")
    st.header("Interactive House Price Predictor", icon=":material/calculate:")
    st.caption("All predictions run through the saved leak-free Scikit-learn pipeline (`artifacts/best_model.joblib`).")

    default_city = st.session_state.get("prefill_city") or cities[0]
    city_index = cities.index(default_city) if default_city in cities else 0

    col_form, col_result = st.columns([1.25, 1.0], gap="large")

    with col_form:
        with st.container(border=True, key="predictor_panel"):
            st.subheader("Property characteristics")
            selected_city = st.selectbox("City", options=cities, index=city_index, key="pred_city")

            known_locs = city_locations.get(selected_city, [])
            custom_option = "Other / Enter Custom Locality..."
            loc_options = known_locs + [custom_option] if known_locs else [custom_option]

            pref_loc = st.session_state.get("prefill_location")
            loc_idx = loc_options.index(pref_loc) if pref_loc in loc_options else 0

            loc_choice = st.selectbox("Locality / Neighborhood", options=loc_options, index=loc_idx, key="pred_loc_select")
            if loc_choice == custom_option:
                selected_location = st.text_input("Custom locality name", value="Central Area", key="pred_loc_custom")
            else:
                selected_location = loc_choice

            c1, c2, c3 = st.columns(3)
            default_area = int(st.session_state.get("prefill_area") or 1200)
            default_bhk = int(st.session_state.get("prefill_bhk") or 2)
            area = c1.number_input("Area (sq. ft.)", min_value=150, max_value=20000, value=default_area, step=50, key="pred_area")
            bedrooms = c2.number_input("Bedrooms (BHK)", min_value=1, max_value=9, value=default_bhk, step=1, key="pred_bhk")
            sale_type = c3.segmented_control("Sale type", options=["New", "Resale"], default="New", key="pred_sale")
            resale = 1 if sale_type == "Resale" else 0

            disclose = st.toggle("Specify amenities & furnishing indicators", value=False, key="pred_disclose")
            amenity_inputs: Dict[str, int] = {}
            if disclose:
                selected_amenities = st.pills(
                    "Available amenities",
                    options=[
                        "CarParking",
                        "LiftAvailable",
                        "PowerBackup",
                        "24X7Security",
                        "Gymnasium",
                        "SwimmingPool",
                        "ClubHouse",
                        "Gasconnection",
                        "AC",
                        "Wardrobe",
                    ],
                    selection_mode="multi",
                    default=["CarParking", "LiftAvailable", "PowerBackup"],
                    key="pred_amenities",
                )
                for a_col in [
                    "CarParking",
                    "LiftAvailable",
                    "PowerBackup",
                    "24X7Security",
                    "Gymnasium",
                    "SwimmingPool",
                    "ClubHouse",
                    "Gasconnection",
                    "AC",
                    "Wardrobe",
                ]:
                    amenity_inputs[a_col] = 1 if a_col in (selected_amenities or []) else 0
            else:
                amenity_inputs["CarParking"] = AMENITY_MISSING_SENTINEL

            predict_clicked = st.button(
                "Predict Property Price",
                type="primary",
                width="stretch",
                icon=":material/auto_awesome:",
                key="predict_submit_btn",
            )

    with col_result:
        with st.container(border=True, key="result_panel"):
            st.subheader("Valuation result")
            if predict_clicked:
                payload = {
                    "City": selected_city,
                    "Location": selected_location,
                    "Area": area,
                    "No. of Bedrooms": bedrooms,
                    "Resale": resale,
                    **amenity_inputs,
                }
                try:
                    result = predictor.predict(payload)
                    st.success("Estimate computed using saved ML pipeline.", icon=":material/check_circle:")
                    m1, m2 = st.columns(2)
                    m1.metric("Estimated Selling Price", result["formatted_price"], border=True)
                    m2.metric("Estimated Price / Sq.Ft.", f"INR {result['estimated_price_per_sqft']:,.0f}", border=True)
                    st.caption(
                        f"Model: **{result['model_algorithm']}** · Exact INR: **{result['predicted_price_inr']:,.0f}** · "
                        f"Amenities: **{'Disclosed' if disclose else 'Undisclosed (sentinel 9)'}**"
                    )

                    st.session_state["prediction_history"].insert(
                        0,
                        {
                            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "City": selected_city,
                            "Location": selected_location,
                            "Area_SqFt": area,
                            "BHK": bedrooms,
                            "Sale_Type": sale_type or "New",
                            "Predicted_Price": result["formatted_price"],
                            "Predicted_INR": result["predicted_price_inr"],
                        },
                    )
                except ValueError as exc:
                    st.error(f"Invalid input: {exc}", icon=":material/error:")
            else:
                st.info(
                    "Adjust city, locality, area, bedrooms, or amenities on the left and click **Predict Property Price**.",
                    icon=":material/info:",
                )

# ---------------------------------------------------------------------------
# VIEW C: Interactive Model Performance & Feature Importance Dashboard (ECharts)
# ---------------------------------------------------------------------------
if active_view == "Model Dashboard":
    st.header("Model Performance & Feature Intelligence", icon=":material/analytics:")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Model", best_algo, border=True)
    k2.metric("5-Fold CV RMSE", f"{eval_metrics.get('cv_rmse_lakhs', 0):.2f} L", border=True)
    k3.metric("Test Median AE", f"{eval_metrics.get('test_medae_lakhs', 0):.2f} L", border=True)
    k4.metric("Test Log10-R²", f"{eval_metrics.get('test_log10_r2', 0):.4f}", border=True)

    try:
        comp_df = load_comparison_results()
        st.subheader("Cross-validation vs. untouched test benchmark")
        c_chart1, c_chart2 = st.columns(2, gap="large")

        with c_chart1:
            rmse_df = comp_df[["Model", "CV_RMSE_Lakhs", "Test_RMSE_Lakhs"]].rename(
                columns={"CV_RMSE_Lakhs": "5-Fold CV RMSE (L)", "Test_RMSE_Lakhs": "Test RMSE (L)"}
            )
            st.echarts_chart(
                {
                    "title": {"text": "RMSE Comparison (Lower is Better)"},
                    "tooltip": {"trigger": "axis"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": rmse_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"name": "INR Lakhs"},
                    "series": [{"type": "bar"}, {"type": "bar"}],
                },
                alt="RMSE comparison across Gradient Boosting, Random Forest, and Linear Regression",
            )

        with c_chart2:
            mae_df = comp_df[["Model", "CV_MAE_Lakhs", "Test_MAE_Lakhs", "Test_MedAE_Lakhs"]].rename(
                columns={
                    "CV_MAE_Lakhs": "5-Fold CV MAE (L)",
                    "Test_MAE_Lakhs": "Test MAE (L)",
                    "Test_MedAE_Lakhs": "Test MedAE (L)",
                }
            )
            st.echarts_chart(
                {
                    "title": {"text": "MAE & Median Error Comparison (Lower is Better)"},
                    "tooltip": {"trigger": "axis"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": mae_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"name": "INR Lakhs"},
                    "series": [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
                },
                alt="MAE and Median Absolute Error comparison across the three regression models",
            )

        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            alt="Model comparison metrics table across 5-fold cross-validation and untouched test split",
        )
    except FileNotFoundError:
        st.warning("Run `python -m src.train` to generate `reports/model_comparison.csv`.")

    fi_records = metadata.get("top_feature_importances", [])
    if fi_records:
        st.subheader("Top 15 Feature Importances (Gradient Boosting)")
        fi_df = pd.DataFrame(fi_records).head(15).sort_values("Importance", ascending=True)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "28%", "right": "6%", "top": "6%", "bottom": "8%"},
                "dataset": {"source": fi_df},
                "xAxis": {"type": "value", "name": "Importance"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Importance", "y": "Feature"},
                    }
                ],
            },
            height=440,
            alt="Top 15 feature importances led by Area, City_Mumbai, and AreaPerBedroom",
        )

    st.subheader("Diagnostic & EDA Gallery")
    gallery = [
        ("09_actual_vs_predicted.png", "Actual vs. predicted selling prices across all three models"),
        ("10_residual_analysis.png", "Residual distribution centered around zero log-error"),
        ("01_missing_values_analysis.png", "Hidden sentinel 9 MNAR missingness across 6 cities"),
        ("06_location_city_price_comparison.png", "City-wise median vs mean price and top 15 premium localities"),
    ]
    g_cols = st.columns(2, gap="medium")
    for idx, (fname, alt_desc) in enumerate(gallery):
        img_file = VISUALIZATIONS_DIR / fname
        if img_file.exists():
            g_cols[idx % 2].image(str(img_file), caption=alt_desc, alt=alt_desc, width="stretch")

# ---------------------------------------------------------------------------
# VIEW D: Prediction History
# ---------------------------------------------------------------------------
if active_view == "Prediction History":
    st.header("Session Prediction History", icon=":material/history:")
    history = st.session_state["prediction_history"]
    if history:
        hist_df = pd.DataFrame(history)
        st.dataframe(
            hist_df,
            width="stretch",
            hide_index=True,
            alt="Session history of predicted property valuations",
        )
        c_dl, c_clr, _ = st.columns([1.2, 1, 2])
        c_dl.download_button(
            "Download History CSV",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="house_price_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        if c_clr.button("Clear History", icon=":material/delete:", width="stretch"):
            st.session_state["prediction_history"] = []
            st.rerun()
    else:
        st.info(
            "No predictions generated in this session yet. Try the Quick Estimator or Price Predictor!",
            icon=":material/info:",
        )

