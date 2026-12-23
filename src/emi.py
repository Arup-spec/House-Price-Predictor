"""Home Loan EMI Calculator and Amortization Engine for EstateIQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd


@dataclass(frozen=True)
class EMIInputs:
    """Validated inputs for reducing-balance EMI calculation."""

    property_price: float
    down_payment: float
    annual_interest_rate: float
    tenure_years: int
    extra_monthly_payment: float = 0.0
    monthly_gross_income: float | None = None


def validate_emi_inputs(inputs: EMIInputs) -> None:
    """Validate loan parameters and catch impossible configurations."""
    if inputs.property_price <= 0:
        raise ValueError("`property_price` must be greater than 0.")
    if inputs.down_payment < 0 or inputs.down_payment >= inputs.property_price:
        raise ValueError("`down_payment` must be >= 0 and strictly less than `property_price`.")
    if inputs.annual_interest_rate < 0 or inputs.annual_interest_rate > 35:
        raise ValueError("`annual_interest_rate` must be between 0% and 35%.")
    if inputs.tenure_years < 1 or inputs.tenure_years > 40:
        raise ValueError("`tenure_years` must be between 1 and 40 years.")
    if inputs.extra_monthly_payment < 0:
        raise ValueError("`extra_monthly_payment` cannot be negative.")
    if inputs.monthly_gross_income is not None and inputs.monthly_gross_income <= 0:
        raise ValueError("`monthly_gross_income` must be greater than 0 when provided.")


def _standard_emi(principal: float, monthly_rate: float, total_months: int) -> float:
    """Compute standard reducing-balance monthly EMI."""
    if monthly_rate == 0:
        return principal / float(total_months)
    factor = (1.0 + monthly_rate) ** total_months
    return principal * monthly_rate * factor / (factor - 1.0)


def calculate_emi(inputs: EMIInputs) -> Dict[str, Any]:
    """Calculate EMI, total interest, affordability, and full amortization schedule."""
    validate_emi_inputs(inputs)

    loan_amount = float(inputs.property_price - inputs.down_payment)
    n_months = int(inputs.tenure_years * 12)
    monthly_rate = float(inputs.annual_interest_rate) / (12.0 * 100.0)

    base_emi = _standard_emi(loan_amount, monthly_rate, n_months)
    base_total_repayment = base_emi * n_months
    base_total_interest = base_total_repayment - loan_amount

    # Simulate month-by-month reducing-balance amortization (handles extra monthly prepayment)
    balance = loan_amount
    schedule = []
    total_interest_paid = 0.0
    total_principal_paid = 0.0
    month = 0

    while balance > 1e-6 and month < n_months * 2:
        month += 1
        interest_component = balance * monthly_rate
        planned_payment = base_emi + inputs.extra_monthly_payment
        actual_payment = min(planned_payment, balance + interest_component)
        principal_component = actual_payment - interest_component
        balance = max(0.0, balance - principal_component)

        total_interest_paid += interest_component
        total_principal_paid += principal_component

        schedule.append(
            {
                "Month": month,
                "Year": ((month - 1) // 12) + 1,
                "EMI_Paid": round(actual_payment, 2),
                "Principal_Paid": round(principal_component, 2),
                "Interest_Paid": round(interest_component, 2),
                "Remaining_Balance": round(balance, 2),
            }
        )

    schedule_df = pd.DataFrame(schedule)
    annual_df = (
        schedule_df.groupby("Year", as_index=False)
        .agg(
            Principal_Paid=("Principal_Paid", "sum"),
            Interest_Paid=("Interest_Paid", "sum"),
            Total_Paid=("EMI_Paid", "sum"),
            Ending_Balance=("Remaining_Balance", "min"),
        )
        .round(2)
    )

    total_repayment = total_principal_paid + total_interest_paid
    months_saved = max(0, n_months - month)
    interest_saved = max(0.0, base_total_interest - total_interest_paid)

    effective_emi = base_emi + inputs.extra_monthly_payment
    affordability = None
    if inputs.monthly_gross_income is not None:
        ratio_pct = (effective_emi / inputs.monthly_gross_income) * 100.0
        if ratio_pct <= 35.0:
            tier = "Comfortable (<= 35% of gross monthly income)"
        elif ratio_pct <= 50.0:
            tier = "Moderate Stretch (35% - 50% of gross monthly income)"
        else:
            tier = "High Burden (> 50% of gross monthly income)"
        affordability = {
            "emi_to_income_pct": round(ratio_pct, 1),
            "tier": tier,
        }

    return {
        "loan_amount": round(loan_amount, 2),
        "monthly_emi": round(base_emi, 2),
        "effective_monthly_payment": round(effective_emi, 2),
        "total_principal": round(total_principal_paid, 2),
        "total_interest": round(total_interest_paid, 2),
        "total_repayment": round(total_repayment, 2),
        "scheduled_months": n_months,
        "actual_months": month,
        "months_saved": months_saved,
        "interest_saved": round(interest_saved, 2),
        "affordability": affordability,
        "monthly_schedule": schedule_df,
        "annual_schedule": annual_df,
    }
