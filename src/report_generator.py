"""PDF Property Valuation Report generator using fpdf2 for EstateIQ."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
from fpdf import FPDF


def _ascii_safe(text: Any) -> str:
    """Ensure text renders cleanly with built-in Helvetica PDF fonts."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


class _EstateIQPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(26, 107, 255)
        self.cell(0, 8, "EstateIQ - Property Valuation Report", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(220, 224, 230)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 118, 129)
        self.cell(0, 10, f"EstateIQ Analytical Estimate | Page {self.page_no()}", align="C")


def generate_valuation_pdf_bytes(
    prediction_result: Dict[str, Any],
    metadata: Dict[str, Any],
    shap_explanation: Dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean, downloadable PDF valuation report as bytes."""
    pdf = _EstateIQPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    validated = prediction_result["validated_input"]
    interval = prediction_result.get("prediction_interval") or {}
    eval_metrics = metadata.get("evaluation_metrics", {})
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Meta line
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(90, 98, 110)
    pdf.cell(0, 6, _ascii_safe(f"Generated: {generated_utc} | Model Version: {metadata.get('model_version', '2.0.0')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Valuation Summary Box
    pdf.set_fill_color(244, 247, 255)
    pdf.set_draw_color(26, 107, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(17, 19, 23)
    pdf.cell(0, 8, "1. Valuation Estimate Summary", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(26, 107, 255)
    pdf.cell(
        0,
        10,
        _ascii_safe(f"Estimated Price: {prediction_result['formatted_price']} (INR {prediction_result['predicted_price_inr']:,.0f})"),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(30, 35, 42)
    pdf.cell(
        0,
        7,
        _ascii_safe(f"Estimated Price / Sq.Ft.: INR {prediction_result['estimated_price_per_sqft']:,.0f} | Reliability: {prediction_result.get('reliability_tier', 'Standard')}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    if interval.get("low_formatted") and interval.get("high_formatted"):
        pdf.cell(
            0,
            7,
            _ascii_safe(
                f"Statistical 80% Historical Error Interval: {interval['low_formatted']} to {interval['high_formatted']} (not a guaranteed market range)"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    pdf.ln(4)

    # Property Details
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(17, 19, 23)
    pdf.cell(0, 8, "2. Property Profile", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10.5)
    sale_label = "Resale" if validated.get("Resale", 0) == 1 else "New Property"
    details: List[str] = [
        f"City: {validated['City']}",
        f"Locality: {validated['Location']}",
        f"Area: {validated['Area']:,.0f} sq. ft.",
        f"Configuration: {validated['No. of Bedrooms']} BHK | Sale Type: {sale_label}",
        f"Furnishing Proxy: {prediction_result.get('furnishing_proxy', 'Undisclosed')}",
    ]
    for line in details:
        pdf.cell(0, 6.5, _ascii_safe(f"- {line}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Model Information
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Model & Evaluation Context", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6.5,
        _ascii_safe(
            f"Algorithm: {prediction_result.get('model_algorithm', 'Unknown')} | "
            f"Test MedAE: INR {eval_metrics.get('test_medae_lakhs', 0):.2f} L | "
            f"Test MAE: INR {eval_metrics.get('test_mae_lakhs', 0):.2f} L | "
            f"Test Log10-R2: {eval_metrics.get('test_log10_r2', 0):.4f}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # SHAP Explanation
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Key Factors Influencing This Estimate (SHAP)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    if shap_explanation and shap_explanation.get("supported") and isinstance(shap_explanation.get("contributions"), pd.DataFrame):
        for msg in shap_explanation.get("narrative", []):
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 6, _ascii_safe(f"- {msg}"))
    else:
        pdf.cell(pdf.epw, 6.5, "Feature-level SHAP breakdown was not available for this report.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Disclaimer
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(150, 40, 40)
    pdf.cell(pdf.epw, 7, "Important Disclaimer", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(70, 76, 86)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        5.5,
        _ascii_safe(
            "This report is generated by a machine learning model trained on historical Indian residential portal listings. "
            "Predictions are statistical estimates and NOT professional property appraisals or guaranteed market prices. "
            "Unobserved attributes (exact floor, property age, builder reputation, legal title, and street frontage) can "
            "materially affect real transaction values."
        ),
    )

    return bytes(pdf.output())
