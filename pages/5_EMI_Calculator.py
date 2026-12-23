"""Page 5: Interactive Home Loan EMI Calculator & Amortization Schedule."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_utils import format_inr
from src.emi import EMIInputs, calculate_emi
from src.ui_helpers import ensure_session_defaults, style_plotly_figure

ensure_session_defaults()

st.title("Home Loan EMI Calculator", icon=":material/account_balance:")
st.caption("Standard reducing-balance EMI calculation with optional monthly prepayment and affordability check.")

latest = st.session_state.get("latest_prediction")
default_price = int(latest["predicted_price_inr"]) if latest else 7_500_000

col_in, col_out = st.columns([1.0, 1.35], gap="large")

with col_in:
    with st.container(border=True):
        st.subheader("Loan parameters")
        prop_price = st.number_input(
            "Property price (INR)",
            min_value=100_000,
            max_value=1_000_000_000,
            value=default_price,
            step=100_000,
            key="emi_price",
        )
        down_pay = st.number_input(
            "Down payment (INR)",
            min_value=0,
            max_value=int(prop_price - 1),
            value=int(prop_price * 0.20),
            step=50_000,
            key="emi_down",
        )
        interest_rate = st.slider("Annual interest rate (% p.a.)", 4.0, 18.0, 8.5, 0.1, key="emi_rate")
        tenure_years = st.slider("Loan tenure (years)", 1, 35, 20, key="emi_tenure")
        extra_payment = st.number_input(
            "Optional additional monthly prepayment (INR)",
            min_value=0,
            max_value=5_000_000,
            value=0,
            step=2000,
            key="emi_extra",
        )
        use_income = st.toggle("Check EMI-to-income affordability", value=True, key="emi_use_inc")
        monthly_income = None
        if use_income:
            monthly_income = st.number_input(
                "Gross monthly household income (INR)",
                min_value=10_000,
                max_value=50_000_000,
                value=180_000,
                step=10_000,
                key="emi_income",
            )

with col_out:
    try:
        res = calculate_emi(
            EMIInputs(
                property_price=float(prop_price),
                down_payment=float(down_pay),
                annual_interest_rate=float(interest_rate),
                tenure_years=int(tenure_years),
                extra_monthly_payment=float(extra_payment),
                monthly_gross_income=float(monthly_income) if monthly_income else None,
            )
        )
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("Monthly EMI", f"INR {res['monthly_emi']:,.0f}", border=True)
    m2.metric("Loan Amount", format_inr(res["loan_amount"]), border=True)
    m3.metric("Total Interest", format_inr(res["total_interest"]), border=True)

    m4, m5, m6 = st.columns(3)
    m4.metric("Total Principal", format_inr(res["total_principal"]), border=True)
    m5.metric("Total Repayment", format_inr(res["total_repayment"]), border=True)
    m6.metric("Effective Tenure", f"{res['actual_months']} months", border=True)

    if res["months_saved"] > 0:
        st.success(
            f"Adding **INR {extra_payment:,.0f}/month** prepayment saves **{res['months_saved']} months** "
            f"and **{format_inr(res['interest_saved'])}** in total interest.",
            icon=":material/savings:",
        )

    aff = res.get("affordability")
    if aff:
        st.info(
            f"**Affordability Indicator:** Total monthly outflow covers **{aff['emi_to_income_pct']:.1f}%** "
            f"of gross monthly income — **{aff['tier']}**.",
            icon=":material/verified:",
        )

    c1, c2 = st.columns([1.0, 1.3], gap="medium")
    with c1:
        pie_fig = px.pie(
            names=["Principal", "Total Interest"],
            values=[res["total_principal"], res["total_interest"]],
            hole=0.5,
            title="Principal vs. Interest Breakdown",
        )
        st.plotly_chart(
            style_plotly_figure(pie_fig, 340),
            width="stretch",
            alt="Donut chart splitting total loan repayment into principal and interest",
        )
    with c2:
        ann_df = res["annual_schedule"]
        bar_fig = px.bar(
            ann_df,
            x="Year",
            y=["Principal_Paid", "Interest_Paid"],
            title="Annual Principal vs. Interest Amortization",
            labels={"value": "INR", "variable": "Component"},
        )
        st.plotly_chart(
            style_plotly_figure(bar_fig, 340),
            width="stretch",
            alt="Stacked bar chart of annual principal and interest payments over the loan tenure",
        )

    with st.expander("View & download full repayment schedule", icon=":material/table_view:"):
        st.dataframe(
            res["annual_schedule"],
            width="stretch",
            hide_index=True,
            alt="Annual home loan amortization schedule",
        )
        st.download_button(
            "Download Monthly Schedule CSV",
            data=res["monthly_schedule"].to_csv(index=False).encode("utf-8"),
            file_name="estateiq_emi_schedule.csv",
            mime="text/csv",
            icon=":material/download:",
        )
