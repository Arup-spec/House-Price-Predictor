"""Unit tests for Investment & Rental Yield ROI Analyzer."""

from __future__ import annotations

import pytest

from src.investment import InvestmentInputs, analyze_investment


def test_investment_yield_and_cash_on_cash_calculation() -> None:
    """Verify gross/net yield, cash-on-cash return, and break-even math."""
    res = analyze_investment(
        InvestmentInputs(
            purchase_price=10_000_000,
            down_payment=2_000_000,
            monthly_rent=35_000,
            annual_maintenance=40_000,
            annual_property_tax=15_000,
            other_annual_expenses=5_000,
            investment_years=10,
        )
    )
    assert res["annual_rental_income"] == pytest.approx(420_000.0)
    assert res["annual_operating_expenses"] == pytest.approx(60_000.0)
    assert res["net_annual_rental_income"] == pytest.approx(360_000.0)
    assert res["gross_rental_yield_pct"] == pytest.approx(4.2)
    assert res["net_rental_yield_pct"] == pytest.approx(3.6)
    assert res["cash_on_cash_return_pct"] == pytest.approx(18.0)
    assert res["break_even_years"] == pytest.approx(27.8, abs=0.1)
    assert len(res["projection_schedule"]) == 10


def test_investment_zero_down_payment_and_negative_net_edge_cases() -> None:
    """Zero down payment or expenses >= rent must return None safely instead of ZeroDivisionError."""
    res = analyze_investment(
        InvestmentInputs(
            purchase_price=5_000_000,
            down_payment=0,
            monthly_rent=5_000,
            annual_maintenance=80_000,
            investment_years=5,
        )
    )
    assert res["cash_on_cash_return_pct"] is None
    assert res["break_even_years"] is None
    assert res["net_annual_rental_income"] < 0


def test_investment_rejects_invalid_inputs() -> None:
    """Negative rent or down payment exceeding price must raise ValueError."""
    with pytest.raises(ValueError):
        analyze_investment(InvestmentInputs(purchase_price=5_000_000, down_payment=6_000_000, monthly_rent=20_000))
    with pytest.raises(ValueError):
        analyze_investment(InvestmentInputs(purchase_price=5_000_000, down_payment=1_000_000, monthly_rent=-100))
