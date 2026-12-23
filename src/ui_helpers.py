"""Shared Streamlit caching, session-state initialization, and Plotly helpers."""

from __future__ import annotations

import uuid
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explainability import compute_global_shap_summary
from src.market_analysis import load_market_dataframe
from src.predict import HousePricePredictor, load_city_wise_results, load_comparison_results


def ensure_session_defaults() -> str:
    """Initialize all shared Streamlit session state keys once and return session UUID."""
    if "estateiq_session_id" not in st.session_state:
        st.session_state["estateiq_session_id"] = str(uuid.uuid4())
    if "latest_prediction" not in st.session_state:
        st.session_state["latest_prediction"] = None
    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []
    if "prefill_valuation" not in st.session_state:
        st.session_state["prefill_valuation"] = None
    return str(st.session_state["estateiq_session_id"])


@st.cache_resource
def get_predictor() -> HousePricePredictor:
    """Load and cache the trained ML pipeline and metadata across reruns."""
    return HousePricePredictor()


@st.cache_data(ttl=3600)
def get_market_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and cache the deduplicated historical market dataset."""
    return load_market_dataframe()


@st.cache_data(ttl=3600)
def get_comparison_df() -> pd.DataFrame:
    """Load cached model comparison metrics."""
    return load_comparison_results()


@st.cache_data(ttl=3600)
def get_city_metrics_df() -> pd.DataFrame:
    """Load cached city-wise evaluation metrics."""
    return load_city_wise_results()


@st.cache_data(ttl=3600)
def get_global_shap_data(max_samples: int = 220) -> Dict[str, Any]:
    """Compute and cache global SHAP summary values on historical listings."""
    predictor = get_predictor()
    market_df, _ = get_market_data()
    feature_cols = [c for c in predictor.input_features if c in market_df.columns]
    return compute_global_shap_summary(
        predictor.pipeline,
        market_df[feature_cols],
        max_samples=max_samples,
    )


def style_plotly_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent EstateIQ typography, gridlines, and margins to Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=48, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_valuation_disclaimer() -> None:
    """Display an honest non-appraisal disclaimer."""
    st.caption(
        "Disclaimer: EstateIQ valuations are machine learning estimates derived from historical "
        "Indian residential listings. They are not professional appraisals or guaranteed market prices."
    )
