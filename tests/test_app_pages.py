"""Headless Streamlit AppTest verification across EstateIQ entrypoint & pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAGE_FILES = [
    "pages/0_Overview.py",
    "pages/1_Property_Valuation.py",
    "pages/2_Market_Insights.py",
    "pages/3_Compare_Properties.py",
    "pages/4_Investment_Analyzer.py",
    "pages/5_EMI_Calculator.py",
    "pages/6_Explainable_AI.py",
    "pages/7_AI_Assistant.py",
    "pages/8_Prediction_History.py",
    "pages/9_Bulk_Prediction.py",
    "pages/10_Model_Performance.py",
    "pages/11_Admin_Monitoring.py",
]


def test_entrypoint_app_renders_without_exception() -> None:
    """Main `app.py` navigation entrypoint must run cleanly."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"app.py raised: {at.exception}"


@pytest.mark.parametrize("page_rel_path", PAGE_FILES)
def test_every_streamlit_page_runs_without_exception(page_rel_path: str) -> None:
    """Every EstateIQ page must load and render cleanly without exceptions."""
    at = AppTest.from_file(str(PROJECT_ROOT / page_rel_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{page_rel_path} raised: {at.exception}"
