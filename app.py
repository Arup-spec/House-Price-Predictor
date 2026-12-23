"""EstateIQ — AI-Powered Real Estate Valuation & Investment Intelligence Platform.

Multipage navigation entrypoint powered by Streamlit `st.navigation` and `st.Page`.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_icon=":material/home_work:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Valuation & Discovery": [
        st.Page("pages/0_Overview.py", title="EstateIQ Overview", icon=":material/home:", default=True),
        st.Page("pages/1_Property_Valuation.py", title="Property Valuation", icon=":material/home_work:"),
        st.Page("pages/3_Compare_Properties.py", title="Compare Properties", icon=":material/compare:"),
        st.Page("pages/9_Bulk_Prediction.py", title="Bulk CSV Prediction", icon=":material/upload_file:"),
    ],
    "Market & Financial Analytics": [
        st.Page("pages/2_Market_Insights.py", title="Market Insights & Heatmap", icon=":material/query_stats:"),
        st.Page("pages/4_Investment_Analyzer.py", title="Investment & ROI", icon=":material/trending_up:"),
        st.Page("pages/5_EMI_Calculator.py", title="Home Loan EMI", icon=":material/account_balance:"),
    ],
    "Explainability & AI": [
        st.Page("pages/6_Explainable_AI.py", title="Explainable AI & What-If", icon=":material/psychology:"),
        st.Page("pages/7_AI_Assistant.py", title="AI Real Estate Assistant", icon=":material/smart_toy:"),
    ],
    "Operations & Governance": [
        st.Page("pages/8_Prediction_History.py", title="Prediction History & PDF", icon=":material/history:"),
        st.Page("pages/10_Model_Performance.py", title="Model Performance", icon=":material/analytics:"),
        st.Page("pages/11_Admin_Monitoring.py", title="Admin & Monitoring", icon=":material/admin_panel_settings:"),
    ],
}

pg = st.navigation(pages)
pg.run()
