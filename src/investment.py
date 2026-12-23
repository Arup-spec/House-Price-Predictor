"""Investment and Rental Yield ROI Analyzer for EstateIQ.

All calculations clearly operate on user-entered financial assumptions
and provide transparent, formula-backed outputs without guaranteeing returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd


@dataclass(frozen=True)
class InvestmentInputs:
    """Validated user assumptions for rental investment analysis."""

    purchase_price: float
    down_payment: float
    monthly_rent: float
    annual_maintenance: float = 0.0
    annual_property_tax: float = 0.0
    other_annual_expenses: float = 0.0
    investment_years: int = 10


def validate_investment_inputs(inputs: InvestmentInputs) -> None:
    """Validate all investment calculation assumptions."""
    if inputs.purchase_price <= 0:
        raise ValueError("`purchase_price` must be greater than 0.")
    if inputs.down_payment < 0 or inputs.down_payment > inputs.purchase_price:
        raise ValueError("`down_payment` must be between 0 and `purchase_price`.")
    if inputs.monthly_rent < 0:
        raise ValueError("`monthly_rent` cannot be negative.")
    if inputs.annual_maintenance < 0 or inputs.annual_property_tax < 0 or inputs.other_annual_expenses < 0:
        raise ValueError("Annual operating expenses cannot be negative.")
    if inputs.investment_years < 1 or inputs.investment_years > 50:
        raise ValueError("`investment_years` must be between 1 and 50.")


def analyze_investment(inputs: InvestmentInputs) -> Dict[str, Any]:
    """Compute rental yields, cash-on-cash return, break-even, and schedule."""
    validate_investment_inputs(inputs)

    annual_rental_income = inputs.monthly_rent * 12.0
    annual_operating_expenses = (
        inputs.annual_maintenance + inputs.annual_property_tax + inputs.other_annual_expenses
    )
    net_annual_rental_income = annual_rental_income - annual_operating_expenses

    gross_rental_yield_pct = (annual_rental_income / inputs.purchase_price) * 100.0
    net_rental_yield_pct = (net_annual_rental_income / inputs.purchase_price) * 100.0

    initial_cash_investment = inputs.down_payment
    cash_on_cash_return_pct = (
        (net_annual_rental_income / initial_cash_investment) * 100.0
        if initial_cash_investment > 0
        else None
    )

    break_even_years = (
        (inputs.purchase_price / net_annual_rental_income)
        if net_annual_rental_income > 0
        else None
    )
    cash_break_even_years = (
        (initial_cash_investment / net_annual_rental_income)
        if (net_annual_rental_income > 0 and initial_cash_investment > 0)
        else None
    )

    total_projected_gross_rental = annual_rental_income * inputs.investment_years
    total_projected_net_rental = net_annual_rental_income * inputs.investment_years

    schedule_rows = []
    cumulative_net = 0.0
    for yr in range(1, inputs.investment_years + 1):
        cumulative_net += net_annual_rental_income
        schedule_rows.append(
            {
                "Year": yr,
                "Annual_Gross_Rent": round(annual_rental_income, 2),
                "Annual_Expenses": round(annual_operating_expenses, 2),
                "Annual_Net_Income": round(net_annual_rental_income, 2),
                "Cumulative_Net_Income": round(cumulative_net, 2),
            }
        )

    return {
        "purchase_price": round(inputs.purchase_price, 2),
        "initial_cash_investment": round(initial_cash_investment, 2),
        "annual_rental_income": round(annual_rental_income, 2),
        "annual_operating_expenses": round(annual_operating_expenses, 2),
        "net_annual_rental_income": round(net_annual_rental_income, 2),
        "gross_rental_yield_pct": round(gross_rental_yield_pct, 2),
        "net_rental_yield_pct": round(net_rental_yield_pct, 2),
        "cash_on_cash_return_pct": (
            round(cash_on_cash_return_pct, 2) if cash_on_cash_return_pct is not None else None
        ),
        "break_even_years": round(break_even_years, 1) if break_even_years is not None else None,
        "cash_break_even_years": (
            round(cash_break_even_years, 1) if cash_break_even_years is not None else None
        ),
        "total_projected_gross_rental": round(total_projected_gross_rental, 2),
        "total_projected_net_rental": round(total_projected_net_rental, 2),
        "projection_schedule": pd.DataFrame(schedule_rows),
    }
