"""Exploratory data analysis charts for telecom customer churn."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import REPORTS_DIR, TARGET_COLUMN


def _save_current_figure(filename: str) -> None:
    output_path = REPORTS_DIR / "figures" / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.assign(churn_flag=(df[TARGET_COLUMN] == "Yes").astype(int))
        .groupby(column, as_index=False)
        .agg(customers=("churn_flag", "size"), churn_rate=("churn_flag", "mean"))
        .sort_values("churn_rate", ascending=False)
    )


def plot_churn_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, palette=["#4C78A8", "#E45756"], legend=False)
    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Customers")
    for container in ax.containers:
        ax.bar_label(container)
    _save_current_figure("01_churn_distribution.png")


def plot_churn_rate_bar(df: pd.DataFrame, column: str, filename: str, title: str) -> None:
    grouped = _churn_rate_by(df, column)
    plt.figure(figsize=(9, 5))
    colors = sns.color_palette("Set2", n_colors=len(grouped))
    ax = plt.gca()
    bars = ax.bar(grouped[column].astype(str), grouped["churn_rate"], color=colors)
    ax.set_title(title)
    ax.set_xlabel(column.replace("_", " ").title())
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, max(0.05, grouped["churn_rate"].max() * 1.2))
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, grouped["churn_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    _save_current_figure(filename)


def plot_tenure_monthly_charge(df: pd.DataFrame) -> None:
    if {"tenure", "monthly_charges"}.issubset(df.columns):
        plt.figure(figsize=(9, 6))
        sns.scatterplot(
            data=df.sample(min(len(df), 1400), random_state=42),
            x="tenure",
            y="monthly_charges",
            hue=TARGET_COLUMN,
            alpha=0.65,
            palette={"No": "#4C78A8", "Yes": "#E45756"},
        )
        plt.title("Tenure vs Monthly Charges by Churn")
        plt.xlabel("Tenure in Months")
        plt.ylabel("Monthly Charges")
        _save_current_figure("05_tenure_vs_monthly_charges.png")


def plot_numeric_correlation(df: pd.DataFrame) -> None:
    numeric_df = df.select_dtypes(include=["number"]).copy()
    if numeric_df.empty:
        return

    numeric_df["churn_flag"] = (df[TARGET_COLUMN] == "Yes").astype(int)
    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.4)
    plt.title("Numeric Feature Correlation Heatmap")
    _save_current_figure("06_numeric_correlation_heatmap.png")


def run_eda(df: pd.DataFrame) -> None:
    """Create all EDA charts used in the report."""

    sns.set_theme(style="whitegrid", context="notebook")
    plot_churn_distribution(df)

    for column, filename, title in [
        ("region", "02_churn_by_region.png", "Churn Rate by Region"),
        ("age_group", "03_churn_by_age_group.png", "Churn Rate by Age Group"),
        ("subscription_plan", "04_churn_by_subscription_plan.png", "Churn Rate by Subscription Plan"),
        ("contract_type", "07_churn_by_contract_type.png", "Churn Rate by Contract Type"),
    ]:
        if column in df.columns:
            plot_churn_rate_bar(df, column, filename, title)

    plot_tenure_monthly_charge(df)
    plot_numeric_correlation(df)
