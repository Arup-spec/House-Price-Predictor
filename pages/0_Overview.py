"""EstateIQ Overview — Editorial Showcase & Quick Valuation Hub."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from src.storage import save_prediction
from src.ui_helpers import (
    ensure_session_defaults,
    get_predictor,
    render_valuation_disclaimer,
)

session_id = ensure_session_defaults()
predictor = get_predictor()
metadata = predictor.metadata
eval_metrics = metadata.get("evaluation_metrics", {})
cities = metadata.get("supported_cities", ["Mumbai", "Bangalore", "Delhi", "Hyderabad", "Chennai", "Kolkata"])
city_locations = metadata.get("city_locations", {})

if "overview_featured_idx" not in st.session_state:
    st.session_state["overview_featured_idx"] = 0


@st.cache_data
def _compute_showcase_cards() -> List[Dict[str, Any]]:
    pred = get_predictor()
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
            "image": "app/static/card_residence.jpg",
        },
    ]
    out: List[Dict[str, Any]] = []
    for item in samples:
        payload = {k: v for k, v in item.items() if k not in {"index", "title", "image"}}
        res = pred.predict(payload)
        out.append({**item, **res})
    return out


st.html(
    """
<style>
  .eq-hero {
    position: relative;
    width: 100%;
    height: 500px;
    border-radius: 22px;
    overflow: hidden;
    background: linear-gradient(180deg, #1b78d6 0%, #2a88e0 55%, #194d85 100%);
    box-shadow: 0 24px 60px rgba(11, 12, 14, 0.14);
    margin-bottom: 1.5rem;
  }
  .eq-hero img.eq-hero-bg {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: cover; object-position: center 62%; z-index: 1;
  }
  .eq-hero-scrim {
    position: absolute; inset: 0; z-index: 2;
    background: linear-gradient(180deg, rgba(16,78,148,0.30) 0%, rgba(16,78,148,0.05) 45%, rgba(10,14,22,0.56) 100%);
  }
  .eq-hero-topbar {
    position: relative; z-index: 4; display: flex; align-items: center;
    justify-content: space-between; padding: 20px 28px; gap: 12px; flex-wrap: wrap;
  }
  .eq-brand-pill {
    background: rgba(255,255,255,0.95); color: #0b0c0e; font-weight: 800;
    font-size: 0.96rem; padding: 8px 18px; border-radius: 999px; letter-spacing: -0.02em;
  }
  .eq-nav-glass {
    display: inline-flex; gap: 14px; align-items: center; background: rgba(255,255,255,0.88);
    backdrop-filter: blur(12px); padding: 8px 20px; border-radius: 999px;
    font-size: 0.84rem; font-weight: 600; color: #1c222b;
  }
  .eq-cta-pill {
    background: #1a6bff; color: #ffffff; font-weight: 700; font-size: 0.84rem;
    padding: 9px 18px; border-radius: 999px; box-shadow: 0 6px 18px rgba(26,107,255,0.35);
  }
  .eq-hero-wordmark {
    position: relative; z-index: 3; text-align: center;
    font-size: clamp(3.6rem, 11vw, 8.6rem); font-weight: 800;
    letter-spacing: -0.045em; line-height: 0.92; color: rgba(255,255,255,0.95);
    margin-top: 8px; text-shadow: 0 8px 30px rgba(8,35,74,0.18);
  }
  .eq-hero-bottom {
    position: absolute; left: 28px; right: 28px; bottom: 22px; z-index: 4;
    display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; color: #fff;
  }
  .eq-glass-chip {
    background: rgba(15,23,42,0.58); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.22); color: #fff;
    padding: 7px 14px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    display: inline-block; margin-right: 6px; margin-bottom: 4px;
  }
  .eq-hero-caption {
    max-width: 360px; text-align: right; font-size: 0.86rem; line-height: 1.45;
    text-shadow: 0 2px 10px rgba(0,0,0,0.45);
  }
  .eq-kicker {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.10em;
    text-transform: uppercase; color: #64748b; margin-bottom: 0.6rem;
  }
  .eq-display-stack {
    font-size: clamp(2.4rem, 4.3vw, 4.0rem); font-weight: 800;
    letter-spacing: -0.04em; line-height: 1.01; margin: 0 0 1rem 0;
  }
  .eq-card-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 16px; align-items: start; }
  .eq-prop-card {
    background: #ffffff; color: #111317; border: 1px solid #e5e7eb;
    border-radius: 18px; padding: 12px; box-shadow: 0 12px 32px rgba(15,23,42,0.06);
  }
  .eq-prop-card.staggered { margin-top: 22px; }
  .eq-prop-card img { width: 100%; height: 148px; object-fit: cover; border-radius: 12px; margin-bottom: 10px; display: block; }
  .eq-prop-price { font-size: 1.2rem; font-weight: 800; letter-spacing: -0.02em; }
  .eq-prop-loc { font-size: 0.84rem; color: #475569; margin: 2px 0 8px 0; }
  .eq-prop-meta {
    display: flex; justify-content: space-between; font-size: 0.76rem; color: #64748b;
    padding-top: 8px; border-top: 1px solid #f1f5f9;
  }
  .eq-dark-band { background: #0b0c0e; color: #f8fafc; border-radius: 24px; padding: 34px 32px; margin: 1.4rem 0; }
  .eq-dark-header {
    display: flex; justify-content: space-between; font-size: 0.82rem; color: #94a3b8;
    padding-bottom: 18px; border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 12px;
  }
  .eq-dark-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 10px; border-bottom: 1px solid rgba(255,255,255,0.12); gap: 16px;
  }
  .eq-dark-row.active { background: rgba(255,255,255,0.05); border-radius: 14px; padding: 16px 16px; }
  .eq-dark-num { font-size: 0.82rem; color: #64748b; font-weight: 600; min-width: 32px; }
  .eq-dark-title { font-size: clamp(1.3rem, 2.5vw, 2.2rem); font-weight: 700; letter-spacing: -0.03em; color: #fff; }
  .eq-dark-pill {
    display: inline-flex; align-items: center; gap: 12px; background: #17191e;
    border: 1px solid rgba(255,255,255,0.14); border-radius: 999px; padding: 6px 14px 6px 6px;
  }
  .eq-dark-pill img { width: 70px; height: 42px; object-fit: cover; border-radius: 999px; }
  .eq-sunset-box { position: relative; width: 100%; height: 430px; border-radius: 24px; overflow: hidden; margin: 1.4rem 0; }
  .eq-sunset-box img.eq-sunset-bg { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; z-index: 1; }
  .eq-sunset-scrim {
    position: absolute; inset: 0; z-index: 2;
    background: linear-gradient(180deg, rgba(15,23,42,0.48) 0%, rgba(15,23,42,0.08) 50%, rgba(15,23,42,0.58) 100%);
  }
  .eq-sunset-top {
    position: relative; z-index: 3; display: flex; justify-content: space-between;
    padding: 22px 28px; color: rgba(255,255,255,0.92); font-size: 0.84rem; font-weight: 600;
  }
  .eq-glass-grid {
    position: relative; z-index: 3; display: grid;
    grid-template-columns: repeat(2, minmax(220px, 290px)); justify-content: space-between;
    gap: 100px 24px; padding: 20px 34px;
  }
  .eq-glass-card {
    background: rgba(255,255,255,0.16); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.30); border-radius: 16px;
    padding: 12px 16px; color: #fff; box-shadow: 0 10px 28px rgba(0,0,0,0.18);
  }
  .eq-glass-card h4 { margin: 0 0 4px 0; font-size: 0.9rem; font-weight: 700; color: #fff; }
  .eq-glass-card p { margin: 0; font-size: 0.78rem; line-height: 1.4; color: rgba(255,255,255,0.92); }
  @media (max-width: 900px) {
    .eq-hero { height: 420px; }
    .eq-card-grid { grid-template-columns: 1fr; }
    .eq-prop-card.staggered { margin-top: 0; }
    .eq-glass-grid { grid-template-columns: 1fr; gap: 12px; padding: 16px; }
    .eq-sunset-box { height: auto; min-height: 430px; }
  }
</style>
"""
)

best_algo = metadata.get("selected_algorithm", "XGBoost")
medae_l = eval_metrics.get("test_medae_lakhs", 0.0)
log_r2 = eval_metrics.get("test_log10_r2", 0.0)
hyderabad_r2 = next(
    (c.get("R2") for c in metadata.get("city_wise_metrics", []) if c.get("City") == "Hyderabad"),
    None,
)
hyd_chip = f"<span class='eq-glass-chip'>Hyderabad R²: {hyderabad_r2:.3f}</span>" if hyderabad_r2 else ""

st.html(
    f"""
<section class="eq-hero" aria-label="EstateIQ editorial hero banner">
  <img class="eq-hero-bg" src="app/static/hero_villa.jpg" alt="Modern glass villa under clear blue sky" />
  <div class="eq-hero-scrim"></div>
  <div class="eq-hero-topbar">
    <div class="eq-brand-pill">EstateIQ</div>
    <div class="eq-nav-glass">
      <span>6 Indian Metros</span>
      <span>·</span>
      <span>29,135 Unique Listings</span>
      <span>·</span>
      <span>{best_algo} v{metadata.get('model_version', '2.0.0')}</span>
    </div>
    <div class="eq-cta-pill">Intelligent Valuation</div>
  </div>
  <div class="eq-hero-wordmark">EstateIQ</div>
  <div class="eq-hero-bottom">
    <div>
      <span class="eq-glass-chip">Median Error: INR {medae_l:.1f} L</span>
      <span class="eq-glass-chip">Log10-R²: {log_r2:.3f}</span>
      {hyd_chip}
    </div>
    <div class="eq-hero-caption">
      Intelligent Real Estate Valuation &amp; Market Insights — powered by leak-free ML,
      SHAP explainability, ROI analytics, and EMI planning.
    </div>
  </div>
</section>
"""
)

showcase_items = _compute_showcase_cards()

col_left, col_right = st.columns([1.0, 1.15], gap="large", vertical_alignment="center")

with col_left:
    st.html(
        """
<div>
  <div class="eq-kicker">INTELLIGENT REAL ESTATE VALUATION &amp; MARKET INSIGHTS</div>
  <h1 class="eq-display-stack">Homes.<br/>Prices.<br/>Yields.<br/>Insights.</h1>
</div>
"""
    )
    st.write(
        "Estimate residential values, compare properties, inspect SHAP explanations, "
        "analyze rental yields, and calculate home loan EMIs from one unified platform."
    )
    with st.container(border=True, key="overview_quick_box"):
        q1, q2 = st.columns([1, 1.3])
        quick_city = q1.selectbox("City", options=cities, key="ov_quick_city")
        quick_loc = q2.selectbox(
            "Locality",
            options=city_locations.get(quick_city, ["Central"]),
            key="ov_quick_loc",
        )
        q3, q4, q5 = st.columns([1, 1, 1.15], vertical_alignment="bottom")
        quick_area = q3.number_input("Area (sq. ft.)", min_value=100, max_value=50000, value=1200, step=50, key="ov_quick_area")
        quick_bhk = q4.number_input("BHK", min_value=1, max_value=15, value=2, step=1, key="ov_quick_bhk")
        if q5.button("Quick Estimate", type="primary", width="stretch", key="ov_quick_btn"):
            res = predictor.predict(
                {
                    "City": quick_city,
                    "Location": quick_loc,
                    "Area": quick_area,
                    "No. of Bedrooms": quick_bhk,
                }
            )
            st.session_state["latest_prediction"] = res
            save_prediction(session_id, res, model_version=metadata.get("model_version", "2.0.0"))
            st.success(
                f"**{res['formatted_price']}** · ~INR {res['estimated_price_per_sqft']:,.0f}/sq. ft. ({res['reliability_tier']})",
                title=f"{quick_city} — {quick_loc}",
            )

with col_right:
    c0, c1, c2 = showcase_items[0], showcase_items[1], showcase_items[2]
    st.html(
        f"""
<div class="eq-card-grid">
  <div class="eq-prop-card">
    <img src="{c0['image']}" alt="{c0['title']}" />
    <div class="eq-prop-price">{c0['formatted_price']}</div>
    <div class="eq-prop-loc">{c0['Location']}, {c0['City']}</div>
    <div class="eq-prop-meta">
      <span>{c0['No. of Bedrooms']} BHK · {c0['Area']:,} sqft</span>
      <span>INR {c0['estimated_price_per_sqft']:,.0f}/sqft</span>
    </div>
  </div>
  <div class="eq-prop-card staggered">
    <img src="{c1['image']}" alt="{c1['title']}" />
    <div class="eq-prop-price">{c1['formatted_price']}</div>
    <div class="eq-prop-loc">{c1['Location']}, {c1['City']}</div>
    <div class="eq-prop-meta">
      <span>{c1['No. of Bedrooms']} BHK · {c1['Area']:,} sqft</span>
      <span>INR {c1['estimated_price_per_sqft']:,.0f}/sqft</span>
    </div>
  </div>
  <div class="eq-prop-card" style="grid-column: span 2; display: grid; grid-template-columns: 180px 1fr; gap: 14px; align-items: center;">
    <img src="{c2['image']}" alt="{c2['title']}" style="height: 112px; margin-bottom: 0;" />
    <div>
      <div class="eq-prop-price">{c2['formatted_price']}</div>
      <div class="eq-prop-loc">{c2['Location']}, {c2['City']}</div>
      <div class="eq-prop-meta">
        <span>{c2['No. of Bedrooms']} BHK · {c2['Area']:,} sqft · Luxury Segment</span>
        <span>INR {c2['estimated_price_per_sqft']:,.0f}/sqft</span>
      </div>
    </div>
  </div>
</div>
"""
    )

# Obsidian Featured Markets Band
featured_idx = st.session_state["overview_featured_idx"]
rows_html = []
for idx, item in enumerate(showcase_items):
    is_active = idx == featured_idx
    active_cls = "active" if is_active else ""
    pill_html = (
        f"""
        <div class="eq-dark-pill">
          <img src="{item['image']}" alt="{item['title']}" />
          <div>
            <div style="font-weight:700; color:#fff; font-size:0.9rem;">{item['formatted_price']}</div>
            <div style="font-size:0.75rem; color:#94a3b8;">{item['No. of Bedrooms']} BHK · {item['Area']:,} sqft · INR {item['estimated_price_per_sqft']:,.0f}/sqft</div>
          </div>
        </div>
        """
        if is_active
        else f"<span style='font-size:0.78rem; color:#94a3b8;'>{item['City']} · {item['Location']}</span>"
    )
    rows_html.append(
        f"""
        <div class="eq-dark-row {active_cls}">
          <div style="display:flex; align-items:center; gap:20px;">
            <span class="eq-dark-num">{item['index']}</span>
            <span class="eq-dark-title">{item['title']}</span>
          </div>
          {pill_html}
        </div>
        """
    )

st.html(
    f"""
<section class="eq-dark-band" aria-label="Featured Indian residential markets">
  <div class="eq-dark-header">
    <span>/ Featured Markets</span>
    <span>Live ML Valuations Across 4 Flagship Corridors</span>
  </div>
  {''.join(rows_html)}
</section>
"""
)

f1, f2 = st.columns([2.2, 1], vertical_alignment="center")
selected_lbl = f1.segmented_control(
    "Select featured corridor",
    options=[f"{it['index']} · {it['title']}" for it in showcase_items],
    default=f"{showcase_items[featured_idx]['index']} · {showcase_items[featured_idx]['title']}",
    key="ov_featured_selector",
    label_visibility="collapsed",
)
if selected_lbl:
    new_idx = next(
        (i for i, it in enumerate(showcase_items) if f"{it['index']} · {it['title']}" == selected_lbl),
        0,
    )
    if new_idx != st.session_state["overview_featured_idx"]:
        st.session_state["overview_featured_idx"] = new_idx
        st.rerun()

if f2.button("Open in Valuation Studio", type="primary", width="stretch", icon=":material/arrow_forward:", key="ov_open_val_btn"):
    chosen = showcase_items[st.session_state["overview_featured_idx"]]
    st.session_state["prefill_valuation"] = {
        "City": chosen["City"],
        "Location": chosen["Location"],
        "Area": int(chosen["Area"]),
        "No. of Bedrooms": int(chosen["No. of Bedrooms"]),
        "Resale": int(chosen.get("Resale", 0)),
    }
    st.switch_page("pages/1_Property_Valuation.py")

# Golden-Hour Sunset Callout Banner
st.html(
    """
<section class="eq-sunset-box" aria-label="Key property valuation drivers">
  <img class="eq-sunset-bg" src="app/static/sunset_home.jpg" alt="Modern house at sunset on twilight hills" />
  <div class="eq-sunset-scrim"></div>
  <div class="eq-sunset-top">
    <span>/ Valuation Intelligence</span>
    <span>Explainable ML Architecture</span>
  </div>
  <div class="eq-glass-grid">
    <div class="eq-glass-card">
      <h4>Cross-Fitted Micro-Localities</h4>
      <p>City-scoped TargetEncoder retains pricing signals across all 1,790 Indian neighborhoods.</p>
    </div>
    <div class="eq-glass-card">
      <h4>Non-Linear Size &amp; Density</h4>
      <p>LogArea, AreaPerBedroom, and BedroomDensity capture apartment layout efficiency.</p>
    </div>
    <div class="eq-glass-card">
      <h4>Empirical OOF Intervals</h4>
      <p>80% statistical uncertainty intervals calibrated per city from validation residuals.</p>
    </div>
    <div class="eq-glass-card">
      <h4>SHAP &amp; Financial Tools</h4>
      <p>Pair explainable valuations with Rental ROI, EMI amortization, and PDF reports.</p>
    </div>
  </div>
</section>
"""
)

render_valuation_disclaimer()
