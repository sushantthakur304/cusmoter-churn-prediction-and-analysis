"""Shared project paths and constants."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
POWERBI_DIR = PROJECT_ROOT / "powerbi"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_RAW_DATA_PATH = RAW_DATA_DIR / "telecom_churn.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "customer_churn_cleaned.csv"
MODEL_PATH = MODELS_DIR / "logistic_regression_churn.joblib"

TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"
RANDOM_STATE = 42

NUMERIC_OUTLIER_COLUMNS = [
    "age",
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "data_usage_gb",
    "avg_call_duration",
    "customer_service_calls",
]

POWERBI_GROUP_COLUMNS = [
    "region",
    "age_group",
    "subscription_plan",
    "contract_type",
    "internet_service",
]
