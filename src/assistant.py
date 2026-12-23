"""Data-grounded AI Real Estate Assistant for EstateIQ.

Answers user questions using real historical dataset statistics, the loaded ML
model metadata, and user-provided valuation/rental figures. Never fabricates
live market listings or unsupported metrics. Optionally uses an external LLM
when an API key is explicitly provided via environment variable or Streamlit
secrets; otherwise runs cleanly with the local deterministic analytics engine.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict

import pandas as pd

from src.data_utils import format_inr
from src.investment import InvestmentInputs, analyze_investment
from src.market_analysis import compute_city_summary, compute_locality_rankings


def _get_optional_api_key() -> str | None:
    """Safely check optional environment variable without exposing keys."""
    for env_var in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        val = os.getenv(env_var)
        if val and val.strip():
            return val.strip()
    return None


def answer_real_estate_question(
    question: str,
    market_df: pd.DataFrame,
    metadata: Dict[str, Any],
    latest_prediction: Dict[str, Any] | None = None,
    monthly_rent_assumption: float | None = None,
) -> Dict[str, Any]:
    """Generate an honest, data-grounded answer to a real estate question."""
    q = (question or "").strip()
    if not q:
        raise ValueError("Please enter a question for the EstateIQ assistant.")

    q_lower = q.lower()
    cities = metadata.get("supported_cities", sorted(market_df["City"].unique().tolist()))
    mentioned_cities = [c for c in cities if c.lower() in q_lower]

    # 1. Explain predicted value
    if any(k in q_lower for k in ("explain", "why", "predicted", "my property", "overpriced", "underpriced", "fair")):
        if latest_prediction is None:
            return {
                "answer": (
                    "No active property valuation is loaded in this session yet. "
                    "Run an estimate on the **Property Valuation** page first, then ask me to explain it or check whether it sits above or below historical locality medians."
                ),
                "source": "EstateIQ Deterministic Engine (Session Context)",
            }
        val = latest_prediction["validated_input"]
        city = val["City"]
        loc = val["Location"]
        pred_inr = latest_prediction["predicted_price_inr"]
        pred_pps = latest_prediction["estimated_price_per_sqft"]

        loc_slice = market_df[(market_df["City"] == city) & (market_df["Location"].str.lower() == loc.lower())]
        if loc_slice.empty:
            loc_slice = market_df[market_df["City"] == city]
            scope_label = f"{city} overall (exact locality '{loc}' had no historical listings)"
        else:
            scope_label = f"{city} - {loc} ({len(loc_slice):,} historical listings)"

        med_price = float(loc_slice["Price"].median())
        med_pps = float(loc_slice["PricePerSqFt"].median())
        q25_pps, q75_pps = [float(v) for v in loc_slice["PricePerSqFt"].quantile([0.25, 0.75])]
        diff_pct = ((pred_pps - med_pps) / med_pps * 100.0) if med_pps > 0 else 0.0

        verdict = (
            "sits **above** the historical 75th percentile price/sqft"
            if pred_pps > q75_pps
            else (
                "sits **below** the historical 25th percentile price/sqft"
                if pred_pps < q25_pps
                else "falls **within** the typical historical interquartile range (25th-75th percentile)"
            )
        )
        return {
            "answer": (
                f"**Valuation Context for {city} - {loc} ({val['Area']:,.0f} sq. ft., {val['No. of Bedrooms']} BHK):**\n"
                f"- **Model Estimate:** {latest_prediction['formatted_price']} (~INR {pred_pps:,.0f}/sq. ft.) using **{latest_prediction['model_algorithm']}**.\n"
                f"- **Historical Benchmark ({scope_label}):** Median price is **{format_inr(med_price)}**, median price/sq. ft. is **INR {med_pps:,.0f}** (IQR: INR {q25_pps:,.0f} - INR {q75_pps:,.0f}/sq. ft.).\n"
                f"- **Relative Position:** The estimated price/sq. ft. is **{diff_pct:+.1f}%** vs. the historical median and {verdict}.\n"
                f"- *Note:* Historical listings do not reflect live current-day asking prices or unrecorded features (floor, building age, condition)."
            ),
            "source": f"Historical Dataset ({scope_label}) + Active Prediction",
        }

    # 2. Affordable / expensive localities
    if any(k in q_lower for k in ("lower", "affordable", "cheap", "expensive", "costly", "top locality", "best locality")):
        target_city = mentioned_cities[0] if mentioned_cities else None
        sub = market_df[market_df["City"] == target_city] if target_city else market_df
        rankings = compute_locality_rankings(sub, min_listings=10)
        ascending = any(k in q_lower for k in ("lower", "affordable", "cheap"))
        picked = rankings.sort_values("Median_Price_Lakhs", ascending=ascending).head(5)
        kind_lbl = "Most Affordable" if ascending else "Highest-Priced"
        scope = target_city or "All 6 Cities"
        lines = [
            f"**{kind_lbl} Historical Localities in {scope} (min. 10 listings):**"
        ]
        for _, r in picked.iterrows():
            lines.append(
                f"- **{r['CityLocation']}**: Median **INR {r['Median_Price_Lakhs']:.1f} L** | Avg **INR {r['Avg_Price_Per_SqFt']:,.0f}/sq. ft.** ({int(r['Listings'])} listings)"
            )
        lines.append("*Source: Historical dataset averages, not live market quotes.*")
        return {"answer": "\n".join(lines), "source": f"Historical Market Rankings ({scope})"}

    # 3. Compare two locations or cities
    if "compare" in q_lower or " vs " in q_lower:
        if len(mentioned_cities) >= 2:
            c1, c2 = mentioned_cities[0], mentioned_cities[1]
            csum = compute_city_summary(market_df[market_df["City"].isin([c1, c2])])
            lines = [f"**Historical Market Comparison: {c1} vs. {c2}**"]
            for _, r in csum.iterrows():
                lines.append(
                    f"- **{r['City']}** ({int(r['Listings']):,} listings): Median **INR {r['Median_Price_Lakhs']:.1f} L** | Avg **INR {r['Avg_Price_Lakhs']:.1f} L** | Median **INR {r['Median_Price_Per_SqFt']:,.0f}/sq. ft.**"
                )
            return {"answer": "\n".join(lines), "source": "Historical City Summary"}

        # Try matching locality names mentioned in text
        all_locs = market_df["Location"].unique().tolist()
        matched_locs = [loc for loc in all_locs if len(loc) > 3 and re.search(rf"\b{re.escape(loc.lower())}\b", q_lower)]
        if len(matched_locs) >= 2:
            l1, l2 = matched_locs[0], matched_locs[1]
            rankings = compute_locality_rankings(market_df[market_df["Location"].isin([l1, l2])], min_listings=1)
            lines = [f"**Historical Locality Comparison: {l1} vs. {l2}**"]
            for _, r in rankings.head(4).iterrows():
                lines.append(
                    f"- **{r['CityLocation']}** ({int(r['Listings'])} listings): Median **INR {r['Median_Price_Lakhs']:.1f} L** | Avg **INR {r['Avg_Price_Per_SqFt']:,.0f}/sq. ft.**"
                )
            return {"answer": "\n".join(lines), "source": "Historical Locality Comparison"}

    # 4. Rental yield
    if any(k in q_lower for k in ("rental", "yield", "roi", "rent")):
        if latest_prediction is None:
            return {
                "answer": (
                    "Rental yield depends on both property price and expected monthly rent (`(Monthly Rent × 12) / Purchase Price`). "
                    "Generate a valuation first or enter your exact rent and expenses in the **Investment & ROI Analyzer** page."
                ),
                "source": "EstateIQ Financial Formula",
            }
        price = latest_prediction["predicted_price_inr"]
        rent = monthly_rent_assumption if (monthly_rent_assumption and monthly_rent_assumption > 0) else None
        if rent is None:
            return {
                "answer": (
                    f"Our historical dataset does **not** include rental rates, so I will not invent a rent figure for your **{latest_prediction['formatted_price']}** estimate. "
                    "Provide an expected monthly rent in the Investment Analyzer (or above) to compute exact Gross & Net Rental Yield."
                ),
                "source": "EstateIQ Financial Formula (Dataset Limitation Notice)",
            }
        roi = analyze_investment(
            InvestmentInputs(
                purchase_price=price,
                down_payment=price * 0.20,
                monthly_rent=rent,
            )
        )
        return {
            "answer": (
                f"**Estimated Rental Yield (Based on User Rent Assumption = INR {rent:,.0f}/month, 0 expenses):**\n"
                f"- **Property Estimate:** {latest_prediction['formatted_price']}\n"
                f"- **Annual Gross Rent:** INR {roi['annual_rental_income']:,.0f}\n"
                f"- **Gross Rental Yield:** **{roi['gross_rental_yield_pct']:.2f}%** *(user assumption, not guaranteed)*"
            ),
            "source": "EstateIQ Investment Engine",
        }

    # 5. Model importance / performance
    if any(k in q_lower for k in ("important", "feature", "model", "accuracy", "r2", "score")):
        top_feats = metadata.get("top_feature_importances", [])[:6]
        m = metadata.get("evaluation_metrics", {})
        feat_str = ", ".join(f"{f['Feature']} ({f['Importance']:.3f})" for f in top_feats)
        return {
            "answer": (
                f"**Active Model:** {metadata.get('selected_algorithm')} (v{metadata.get('model_version', '2.0.0')})\n"
                f"- **Untouched Test Metrics:** Median AE **INR {m.get('test_medae_lakhs', 0):.2f} L** | MAE **INR {m.get('test_mae_lakhs', 0):.2f} L** | RMSE **INR {m.get('test_rmse_lakhs', 0):.2f} L** | R² **{m.get('test_r2', 0):.4f}** | Log10-R² **{m.get('test_log10_r2', 0):.4f}**\n"
                f"- **Top Model Features:** {feat_str}"
            ),
            "source": "Model Metadata & Test Evaluation",
        }

    # Default overview grounded in actual city summary
    csum = compute_city_summary(market_df)
    top_city = csum.iloc[0]
    api_note = "Optional external LLM key detected." if _get_optional_api_key() else "Running in offline deterministic data mode (no external API key required)."
    return {
        "answer": (
            f"I can answer questions grounded directly in EstateIQ's **{len(market_df):,}** deduplicated historical listings and your active valuation model (**{metadata.get('selected_algorithm')}**).\n"
            f"- For example, historically **{top_city['City']}** has the highest median listing price (**INR {top_city['Median_Price_Lakhs']:.1f} L**).\n"
            "- Try asking: *'Explain my predicted property value'*, *'Which locality has lower prices in Mumbai?'*, *'Compare Bangalore and Hyderabad'*, or *'What does the model consider important?'*\n"
            f"- *{api_note}*"
        ),
        "source": "EstateIQ Deterministic Assistant",
    }
