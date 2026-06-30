"""Run the customer churn prediction and dashboard pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.config import (
    CLEANED_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    MODEL_PATH,
    POWERBI_DIR,
    REPORTS_DIR,
)
from src.dashboard_export import export_powerbi_tables, generate_html_dashboard
from src.data_cleaning import clean_customer_data
from src.data_generator import generate_telecom_churn_data
from src.data_loader import load_customer_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer churn prediction and analysis pipeline."
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run the complete project pipeline. This is the default behavior.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to a raw telecom churn CSV.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=7043,
        help="Rows to generate when no raw CSV exists.",
    )
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help="Overwrite the sample raw dataset with a fresh generated dataset.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip Matplotlib/Seaborn EDA chart generation.",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Skip Scikit-learn model training.",
    )
    return parser.parse_args()


def ensure_directories() -> None:
    for path in [
        DEFAULT_RAW_DATA_PATH.parent,
        CLEANED_DATA_PATH.parent,
        REPORTS_DIR,
        REPORTS_DIR / ".matplotlib",
        REPORTS_DIR / "figures",
        POWERBI_DIR,
        MODEL_PATH.parent,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(REPORTS_DIR / ".matplotlib"))


def resolve_raw_dataset(data_path: Path | None, rows: int, force_generate: bool) -> Path:
    if data_path is not None:
        return data_path

    if force_generate or not DEFAULT_RAW_DATA_PATH.exists():
        df = generate_telecom_churn_data(rows=rows)
        df.to_csv(DEFAULT_RAW_DATA_PATH, index=False)
        print(f"Generated sample telecom dataset: {DEFAULT_RAW_DATA_PATH}")

    return DEFAULT_RAW_DATA_PATH


def save_cleaning_report(report: dict) -> None:
    report_path = REPORTS_DIR / "cleaning_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"Saved cleaning report: {report_path}")


def run_pipeline(args: argparse.Namespace) -> None:
    ensure_directories()

    raw_path = resolve_raw_dataset(args.data_path, args.rows, args.force_generate)
    raw_df = load_customer_data(raw_path)
    cleaned_df, cleaning_report = clean_customer_data(raw_df)
    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
    save_cleaning_report(cleaning_report)
    print(f"Saved cleaned data: {CLEANED_DATA_PATH}")

    if not args.skip_eda:
        from src.eda import run_eda

        run_eda(cleaned_df)
        print(f"Saved EDA charts: {REPORTS_DIR / 'figures'}")

    if not args.skip_model:
        from src.modeling import train_logistic_regression

        metrics = train_logistic_regression(cleaned_df)
        print(f"Saved trained model: {MODEL_PATH}")
        print(f"Model accuracy: {metrics['accuracy']:.3f}")

    export_powerbi_tables(cleaned_df)
    dashboard_path = generate_html_dashboard()
    print(f"Saved Power BI CSV exports: {POWERBI_DIR}")
    print(f"Saved dashboard preview: {dashboard_path}")


if __name__ == "__main__":
    run_pipeline(parse_args())
