"""Data cleaning and feature preparation with Pandas and NumPy."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import NUMERIC_OUTLIER_COLUMNS, TARGET_COLUMN


def _to_snake_case(value: str) -> str:
    value = re.sub(r"(?<!^)(?=[A-Z])", "_", str(value))
    value = re.sub(r"[^0-9a-zA-Z]+", "_", value)
    return value.strip("_").lower()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common telecom churn column names."""

    cleaned = df.copy()
    cleaned.columns = [_to_snake_case(column) for column in cleaned.columns]
    alias_map = {
        "customer_i_d": "customer_id",
        "customerid": "customer_id",
        "contract": "contract_type",
        "plan": "subscription_plan",
        "monthlycharges": "monthly_charges",
        "totalcharges": "total_charges",
        "seniorcitizen": "senior_citizen",
        "internetservice": "internet_service",
        "paymentmethod": "payment_method",
        "paperlessbilling": "paperless_billing",
        "onlinesecurity": "online_security",
        "techsupport": "tech_support",
    }
    return cleaned.rename(columns={k: v for k, v in alias_map.items() if k in cleaned.columns})


def add_project_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add dashboard columns when a real dataset does not include them."""

    cleaned = df.copy()

    if "customer_id" not in cleaned.columns:
        cleaned.insert(0, "customer_id", [f"CUST-{idx:05d}" for idx in range(1, len(cleaned) + 1)])

    if "region" not in cleaned.columns:
        cleaned["region"] = "Unknown"

    if "subscription_plan" not in cleaned.columns:
        if "monthly_charges" in cleaned.columns:
            cleaned["subscription_plan"] = pd.cut(
                cleaned["monthly_charges"],
                bins=[-np.inf, 45, 75, np.inf],
                labels=["Basic", "Standard", "Premium"],
            ).astype(str)
        else:
            cleaned["subscription_plan"] = "Unknown"

    if "age_group" not in cleaned.columns:
        if "age" in cleaned.columns:
            cleaned["age_group"] = pd.cut(
                cleaned["age"],
                bins=[17, 25, 35, 45, 55, 65, np.inf],
                labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"],
            ).astype(str)
        elif "senior_citizen" in cleaned.columns:
            cleaned["age_group"] = np.where(cleaned["senior_citizen"].astype(str).isin(["1", "Yes"]), "Senior", "Non-senior")
        else:
            cleaned["age_group"] = "Unknown"

    return cleaned


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric-looking telecom columns to numeric dtypes."""

    cleaned = df.copy()
    for column in NUMERIC_OUTLIER_COLUMNS + ["senior_citizen"]:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    return cleaned


def fill_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill numeric values with median and categoricals with mode."""

    cleaned = df.copy()
    cleaned = cleaned.replace(r"^\s*$", np.nan, regex=True)
    missing_before = cleaned.isna().sum().loc[lambda series: series > 0].to_dict()

    numeric_columns = cleaned.select_dtypes(include=["number"]).columns
    categorical_columns = cleaned.select_dtypes(exclude=["number"]).columns

    for column in numeric_columns:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    for column in categorical_columns:
        if cleaned[column].isna().any():
            mode = cleaned[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "Unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)

    missing_after = cleaned.isna().sum().loc[lambda series: series > 0].to_dict()
    return cleaned, {
        "missing_before": missing_before,
        "missing_after": missing_after,
    }


def remove_outliers_iqr(
    df: pd.DataFrame, columns: list[str], multiplier: float = 3.0
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove outliers using NumPy percentile-based IQR bounds."""

    cleaned = df.copy()
    existing_columns = [column for column in columns if column in cleaned.columns]
    keep_mask = np.ones(len(cleaned), dtype=bool)
    bounds: dict[str, dict[str, float]] = {}

    for column in existing_columns:
        values = cleaned[column].to_numpy(dtype=float)
        if np.nanstd(values) == 0 or np.unique(values[~np.isnan(values)]).size < 8:
            continue

        q1, q3 = np.nanpercentile(values, [25, 75])
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        column_mask = (values >= lower) & (values <= upper)
        keep_mask &= column_mask
        bounds[column] = {"lower": round(float(lower), 3), "upper": round(float(upper), 3)}

    rows_before = len(cleaned)
    cleaned = cleaned.loc[keep_mask].reset_index(drop=True)

    return cleaned, {
        "rows_before_outlier_removal": rows_before,
        "rows_after_outlier_removal": len(cleaned),
        "rows_removed_as_outliers": rows_before - len(cleaned),
        "iqr_bounds": bounds,
    }


def normalize_target(df: pd.DataFrame) -> pd.DataFrame:
    """Keep churn target as Yes/No for readable analysis and dashboards."""

    cleaned = df.copy()
    if TARGET_COLUMN not in cleaned.columns:
        raise ValueError("Dataset must include a churn target column.")

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].replace(
        {
            "1": "Yes",
            "0": "No",
            "true": "Yes",
            "false": "No",
            "True": "Yes",
            "False": "No",
            "yes": "Yes",
            "no": "No",
        }
    )
    return cleaned


def clean_customer_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete cleaning workflow."""

    report: dict[str, Any] = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
    }

    cleaned = standardize_columns(df)
    cleaned = add_project_columns(cleaned)
    cleaned = coerce_numeric_columns(cleaned)
    cleaned = normalize_target(cleaned)

    cleaned, missing_report = fill_missing_values(cleaned)
    cleaned, outlier_report = remove_outliers_iqr(cleaned, NUMERIC_OUTLIER_COLUMNS)

    report.update(missing_report)
    report.update(outlier_report)
    report["cleaned_rows"] = int(len(cleaned))
    report["cleaned_columns"] = int(cleaned.shape[1])

    return cleaned, report
