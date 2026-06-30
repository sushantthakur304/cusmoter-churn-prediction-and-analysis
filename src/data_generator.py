"""Generate a telecom-style churn dataset for immediate project execution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE


def _choice(rng: np.random.Generator, values: list[str], probs: list[float], rows: int):
    return rng.choice(values, size=rows, p=probs)


def generate_telecom_churn_data(
    rows: int = 7043, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Create a reproducible 7,000+ row telecom churn dataset.

    The generated data includes realistic churn drivers such as short tenure,
    month-to-month contracts, fiber service, higher monthly charges, and support
    tickets. A small amount of missingness and outliers is included so the
    cleaning pipeline demonstrates real project work.
    """

    rng = np.random.default_rng(random_state)

    gender = _choice(rng, ["Female", "Male"], [0.49, 0.51], rows)
    region = _choice(
        rng,
        ["North", "South", "East", "West", "Central"],
        [0.21, 0.24, 0.18, 0.22, 0.15],
        rows,
    )
    subscription_plan = _choice(
        rng, ["Basic", "Standard", "Premium"], [0.41, 0.39, 0.20], rows
    )
    contract_type = _choice(
        rng, ["Month-to-month", "One year", "Two year"], [0.55, 0.25, 0.20], rows
    )
    internet_service = _choice(rng, ["DSL", "Fiber optic", "No"], [0.36, 0.46, 0.18], rows)
    payment_method = _choice(
        rng,
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer",
            "Credit card",
        ],
        [0.34, 0.19, 0.23, 0.24],
        rows,
    )

    age = np.clip(rng.normal(43, 15, rows).round(), 18, 80).astype(int)
    senior_citizen = (age >= 60).astype(int)
    partner = np.where(rng.random(rows) < np.where(age > 35, 0.57, 0.31), "Yes", "No")
    dependents = np.where(rng.random(rows) < np.where(age > 35, 0.39, 0.18), "Yes", "No")

    tenure_base = rng.gamma(shape=2.4, scale=13.5, size=rows)
    tenure_bonus = np.select(
        [contract_type == "One year", contract_type == "Two year"],
        [10, 18],
        default=0,
    )
    tenure = np.clip(tenure_base + tenure_bonus + rng.normal(0, 4, rows), 0, 72).round()

    plan_charge = np.select(
        [subscription_plan == "Basic", subscription_plan == "Standard", subscription_plan == "Premium"],
        [35, 58, 82],
        default=45,
    )
    internet_charge = np.select(
        [internet_service == "DSL", internet_service == "Fiber optic", internet_service == "No"],
        [13, 27, -9],
        default=0,
    )
    monthly_charges = np.clip(
        plan_charge + internet_charge + rng.normal(0, 9, rows), 18, 125
    ).round(2)

    outlier_idx = rng.choice(rows, size=max(8, int(rows * 0.012)), replace=False)
    monthly_charges[outlier_idx] = (monthly_charges[outlier_idx] * rng.uniform(1.8, 2.5, len(outlier_idx))).round(2)

    total_charges = np.maximum(
        monthly_charges * np.maximum(tenure, 1) + rng.normal(0, 90, rows), 0
    ).round(2)

    data_usage_gb = np.select(
        [subscription_plan == "Basic", subscription_plan == "Standard", subscription_plan == "Premium"],
        [
            rng.normal(65, 22, rows),
            rng.normal(145, 45, rows),
            rng.normal(275, 75, rows),
        ],
        default=rng.normal(100, 30, rows),
    )
    data_usage_gb = np.clip(data_usage_gb, 3, None).round(1)

    high_usage_idx = rng.choice(rows, size=max(5, int(rows * 0.01)), replace=False)
    data_usage_gb[high_usage_idx] = (data_usage_gb[high_usage_idx] * rng.uniform(2.2, 3.4, len(high_usage_idx))).round(1)

    online_security = np.where(
        internet_service == "No",
        "No internet service",
        np.where(rng.random(rows) < 0.44, "Yes", "No"),
    )
    tech_support = np.where(
        internet_service == "No",
        "No internet service",
        np.where(rng.random(rows) < 0.39, "Yes", "No"),
    )
    paperless_billing = np.where(rng.random(rows) < 0.61, "Yes", "No")
    num_support_tickets = rng.poisson(
        lam=np.where(contract_type == "Month-to-month", 1.7, 1.0), size=rows
    )
    customer_service_calls = rng.poisson(
        lam=np.where(num_support_tickets >= 3, 2.1, 0.9), size=rows
    )
    avg_call_duration = np.clip(rng.normal(8.5, 3.2, rows), 1, 28).round(1)

    risk_score = (
        -1.6
        + 1.55 * (contract_type == "Month-to-month")
        - 1.05 * (contract_type == "Two year")
        + 1.05 * (internet_service == "Fiber optic")
        + 0.72 * (subscription_plan == "Premium")
        + 0.55 * (payment_method == "Electronic check")
        + 0.62 * (online_security == "No")
        + 0.68 * (tech_support == "No")
        + 0.45 * (paperless_billing == "Yes")
        + 0.62 * (num_support_tickets >= 3)
        + 0.45 * (customer_service_calls >= 3)
        + 0.25 * (senior_citizen == 1)
        + 0.25 * np.isin(region, ["South", "West"])
        + 0.012 * (monthly_charges - monthly_charges.mean())
        - 0.052 * tenure
        + rng.normal(0, 0.55, rows)
    )
    churn_threshold = np.quantile(risk_score, 0.735)
    churn = np.where(risk_score >= churn_threshold, "Yes", "No")

    noise_idx = rng.choice(rows, size=int(rows * 0.025), replace=False)
    churn[noise_idx] = np.where(churn[noise_idx] == "Yes", "No", "Yes")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{idx:05d}" for idx in range(1, rows + 1)],
            "gender": gender,
            "age": age,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "region": region,
            "subscription_plan": subscription_plan,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "tenure": tenure.astype(int),
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_tickets": num_support_tickets,
            "data_usage_gb": data_usage_gb,
            "avg_call_duration": avg_call_duration,
            "customer_service_calls": customer_service_calls,
            "churn": churn,
        }
    )

    missing_total_idx = rng.choice(rows, size=int(rows * 0.011), replace=False)
    df.loc[missing_total_idx, "total_charges"] = np.nan

    missing_region_idx = rng.choice(rows, size=int(rows * 0.006), replace=False)
    df.loc[missing_region_idx, "region"] = np.nan

    df["age_group"] = pd.cut(
        df["age"],
        bins=[17, 25, 35, 45, 55, 65, 80],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"],
    ).astype(str)

    return df
