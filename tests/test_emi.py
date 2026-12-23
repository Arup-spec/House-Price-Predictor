"""Unit tests for Home Loan EMI Calculator."""

from __future__ import annotations

import pytest

from src.emi import EMIInputs, calculate_emi


def test_emi_standard_reducing_balance_calculation() -> None:
    """Verify known EMI benchmark: INR 50L loan @ 8.5% for 20 yrs (~INR 43,391/mo)."""
    res = calculate_emi(
        EMIInputs(
            property_price=6_250_000,
            down_payment=1_250_000,
            annual_interest_rate=8.5,
            tenure_years=20,
            monthly_gross_income=150_000,
        )
    )
    assert res["loan_amount"] == pytest.approx(5_000_000.0)
    assert res["monthly_emi"] == pytest.approx(43_391.16, rel=1e-3)
    assert res["total_principal"] == pytest.approx(5_000_000.0, abs=1.0)
    assert res["total_repayment"] == pytest.approx(res["total_principal"] + res["total_interest"], abs=1.0)
    assert res["affordability"]["emi_to_income_pct"] == pytest.approx(28.9, abs=0.2)
    assert "Comfortable" in res["affordability"]["tier"]


def test_emi_zero_interest_and_prepayment_savings() -> None:
    """Verify 0% interest division and positive prepayment savings."""
    zero_res = calculate_emi(
        EMIInputs(property_price=1_200_000, down_payment=0, annual_interest_rate=0.0, tenure_years=10)
    )
    assert zero_res["monthly_emi"] == pytest.approx(10_000.0)
    assert zero_res["total_interest"] == pytest.approx(0.0)

    prepay_res = calculate_emi(
        EMIInputs(
            property_price=6_000_000,
            down_payment=1_000_000,
            annual_interest_rate=9.0,
            tenure_years=20,
            extra_monthly_payment=10_000,
        )
    )
    assert prepay_res["months_saved"] > 30
    assert prepay_res["interest_saved"] > 1_000_000


def test_emi_rejects_invalid_inputs() -> None:
    """Down payment >= property price or invalid rate must raise ValueError."""
    with pytest.raises(ValueError):
        calculate_emi(EMIInputs(property_price=5_000_000, down_payment=5_000_000, annual_interest_rate=8.5, tenure_years=20))
    with pytest.raises(ValueError):
        calculate_emi(EMIInputs(property_price=5_000_000, down_payment=1_000_000, annual_interest_rate=40.0, tenure_years=20))
