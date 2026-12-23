"""Page 4: Investment & Rental Yield ROI Analyzer."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_utils import format_inr
from src.investment import InvestmentInputs, analyze_investment
from src.ui_helpers import ensure_session_defaults, style_plotly_figure

ensure_session_defaults()

st.title("Investment & ROI Analyzer", icon=":material/trending_up:")
st.caption(
    "All outputs below are computed strictly from your entered financial assumptions. "
    "EstateIQ does not guarantee future rental yields or capital appreciation."
)

latest = st.session_state.get("latest_prediction")
default_price = int(latest["predicted_price_inr"]) if latest else 7_500_000

col_in, col_out = st.columns([1.0, 1.3], gap="large")

with col_in:
    with st.container(border=True):
        st.subheader("User assumptions")
        if latest:
            st.caption(
                f"Pre-filled from your latest valuation: **{latest['formatted_price']}** "
                f"({latest['validated_input']['City']} - {latest['validated_input']['Location']})"
            )

        purchase_price = st.number_input(
            "Property purchase price (INR)",
            min_value=100_000,
            max_value=1_000_000_000,
            value=default_price,
            step=100_000,
            key="inv_price",
        )
        down_payment = st.number_input(
            "Down payment / initial cash investment (INR)",
            min_value=0,
            max_value=int(purchase_price),
            value=int(purchase_price * 0.20),
            step=50_000,
            key="inv_down",
        )
        monthly_rent = st.number_input(
            "Expected monthly rental income (INR)",
            min_value=0,
            max_value=5_000_000,
            value=int(max(5000, round(purchase_price * 0.003 / 500) * 500)),
            step=1000,
            key="inv_rent",
        )
        annual_maint = st.number_input(
            "Annual maintenance cost (INR)",
            min_value=0,
            max_value=5_000_000,
            value=36_000,
            step=2000,
            key="inv_maint",
        )
        annual_tax = st.number_input(
            "Annual property tax (INR)",
            min_value=0,
            max_value=5_000_000,
            value=12_000,
            step=1000,
            key="inv_tax",
        )
        other_exp = st.number_input(
            "Other annual expenses (INR)",
            min_value=0,
            max_value=5_000_000,
            value=12_000,
            step=1000,
            key="inv_other",
        )
        inv_years = st.slider("Investment holding period (years)", 1, 30, 10, key="inv_years")

with col_out:
    try:
        res = analyze_investment(
            InvestmentInputs(
                purchase_price=float(purchase_price),
                down_payment=float(down_payment),
                monthly_rent=float(monthly_rent),
                annual_maintenance=float(annual_maint),
                annual_property_tax=float(annual_tax),
                other_annual_expenses=float(other_exp),
                investment_years=int(inv_years),
            )
        )
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()

    k1, k2, k3 = st.columns(3)
    k1.metric("Gross Rental Yield", f"{res['gross_rental_yield_pct']:.2f}%", border=True)
    k2.metric("Net Rental Yield", f"{res['net_rental_yield_pct']:.2f}%", border=True)
    coc_text = f"{res['cash_on_cash_return_pct']:.2f}%" if res["cash_on_cash_return_pct"] is not None else "N/A (0 Cash)"
    k3.metric("Cash-on-Cash Return", coc_text, border=True)

    k4, k5, k6 = st.columns(3)
    k4.metric("Annual Rental Income", format_inr(res["annual_rental_income"]), border=True)
    k5.metric("Annual Expenses", format_inr(res["annual_operating_expenses"]), border=True)
    k6.metric("Net Annual Income", format_inr(res["net_annual_rental_income"]), border=True)

    be_text = f"{res['break_even_years']:.1f} years" if res["break_even_years"] is not None else "Not reachable (Net <= 0)"
    st.info(
        f"**Projected {inv_years}-Year Total Net Rental Income:** {format_inr(res['total_projected_net_rental'])}  |  "
        f"**Full-Price Break-Even:** {be_text}  \n"
        "*(Assumes constant user-entered rent and expenses without appreciation, vacancy, or loan debt service.)*",
        icon=":material/info:",
    )

    sched = res["projection_schedule"]
    fig = px.bar(
        sched,
        x="Year",
        y=["Annual_Net_Income", "Annual_Expenses"],
        barmode="group",
        title="Projected Annual Net Rental Income vs. Operating Expenses",
        labels={"value": "INR", "variable": "Component"},
    )
    st.plotly_chart(
        style_plotly_figure(fig, 360),
        width="stretch",
        alt="Grouped bar chart comparing annual net rental income and operating expenses across holding years",
    )

    st.dataframe(
        sched,
        width="stretch",
        hide_index=True,
        alt="Year-by-year projected rental cash flow table based on user assumptions",
    )
