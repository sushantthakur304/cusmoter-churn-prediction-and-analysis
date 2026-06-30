"""Export dashboard-ready tables for Power BI and an HTML preview."""

from __future__ import annotations

from html import escape

import pandas as pd

from src.config import CLEANED_DATA_PATH, POWERBI_DIR, POWERBI_GROUP_COLUMNS, REPORTS_DIR, TARGET_COLUMN


def _with_churn_flag(df: pd.DataFrame) -> pd.DataFrame:
    export_df = df.copy()
    export_df["churn_flag"] = (export_df[TARGET_COLUMN] == "Yes").astype(int)
    export_df["retained_flag"] = (export_df[TARGET_COLUMN] == "No").astype(int)
    return export_df


def _aggregate(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(columns, dropna=False)
        .agg(
            customers=("churn_flag", "size"),
            churned_customers=("churn_flag", "sum"),
            retained_customers=("retained_flag", "sum"),
            avg_monthly_charges=("monthly_charges", "mean"),
            avg_tenure=("tenure", "mean"),
        )
        .reset_index()
    )
    grouped["churn_rate"] = grouped["churned_customers"] / grouped["customers"]
    return grouped.sort_values("churn_rate", ascending=False)


def _safe_aggregate(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame | None:
    existing_columns = [column for column in columns if column in df.columns]
    if len(existing_columns) != len(columns):
        return None
    return _aggregate(df, existing_columns)


def export_powerbi_tables(df: pd.DataFrame) -> None:
    """Create CSV tables that Power BI can load directly."""

    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    export_df = _with_churn_flag(df)

    export_df.to_csv(POWERBI_DIR / "customer_churn_cleaned.csv", index=False)

    for column in POWERBI_GROUP_COLUMNS:
        if column in export_df.columns:
            _aggregate(export_df, [column]).to_csv(POWERBI_DIR / f"churn_by_{column}.csv", index=False)

    for columns, filename in [
        (["region", "subscription_plan"], "churn_by_region_and_plan.csv"),
        (["region", "age_group"], "churn_by_region_and_age_group.csv"),
        (["contract_type", "subscription_plan"], "churn_by_contract_and_plan.csv"),
    ]:
        grouped = _safe_aggregate(export_df, columns)
        if grouped is not None:
            grouped.to_csv(POWERBI_DIR / filename, index=False)

    kpis = pd.DataFrame(
        [
            {
                "total_customers": len(export_df),
                "churned_customers": int(export_df["churn_flag"].sum()),
                "retained_customers": int(export_df["retained_flag"].sum()),
                "overall_churn_rate": export_df["churn_flag"].mean(),
                "avg_monthly_charges": export_df["monthly_charges"].mean()
                if "monthly_charges" in export_df.columns
                else None,
                "avg_tenure": export_df["tenure"].mean() if "tenure" in export_df.columns else None,
            }
        ]
    )
    kpis.to_csv(POWERBI_DIR / "executive_kpis.csv", index=False)
    export_df.to_csv(CLEANED_DATA_PATH, index=False)


def _format_percent(value: float) -> str:
    return f"{value:.1%}"


def _bar_table(title: str, data: pd.DataFrame, label_column: str) -> str:
    rows = []
    max_rate = max(float(data["churn_rate"].max()), 0.01)
    for _, row in data.iterrows():
        label = escape(str(row[label_column]))
        rate = float(row["churn_rate"])
        width = max(3, int((rate / max_rate) * 100))
        rows.append(
            f"""
            <tr>
              <td>{label}</td>
              <td>{int(row['customers'])}</td>
              <td>
                <div class="bar-track">
                  <div class="bar-fill" style="width: {width}%"></div>
                </div>
              </td>
              <td class="number">{_format_percent(rate)}</td>
            </tr>
            """
        )

    return f"""
    <section>
      <h2>{escape(title)}</h2>
      <table>
        <thead>
          <tr><th>Segment</th><th>Customers</th><th>Churn Rate</th><th></th></tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </section>
    """


def generate_html_dashboard() -> str:
    """Generate a lightweight dashboard preview from the Power BI CSV exports."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    kpis = pd.read_csv(POWERBI_DIR / "executive_kpis.csv").iloc[0]
    cards = [
        ("Total Customers", f"{int(kpis['total_customers']):,}"),
        ("Churned Customers", f"{int(kpis['churned_customers']):,}"),
        ("Overall Churn Rate", _format_percent(float(kpis["overall_churn_rate"]))),
        ("Avg Monthly Charges", f"${float(kpis['avg_monthly_charges']):,.2f}"),
    ]

    sections = []
    for filename, title, label_column in [
        ("churn_by_region.csv", "Churn Rate by Region", "region"),
        ("churn_by_age_group.csv", "Churn Rate by Age Group", "age_group"),
        ("churn_by_subscription_plan.csv", "Churn Rate by Subscription Plan", "subscription_plan"),
    ]:
        path = POWERBI_DIR / filename
        if path.exists():
            sections.append(_bar_table(title, pd.read_csv(path), label_column))

    card_html = "".join(
        f"""
        <article class="card">
          <span>{escape(label)}</span>
          <strong>{escape(value)}</strong>
        </article>
        """
        for label, value in cards
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Customer Churn Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17202a;
      --muted: #5d6978;
      --line: #d7dde5;
      --panel: #ffffff;
      --page: #f4f7fb;
      --accent: #e45756;
      --accent-soft: #f7c6c6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      color: var(--ink);
      background: var(--page);
    }}
    header {{
      padding: 28px 32px 18px;
      background: #ffffff;
      border-bottom: 1px solid var(--line);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    p {{ margin: 0; color: var(--muted); }}
    main {{
      width: min(1180px, calc(100% - 32px));
      margin: 24px auto 40px;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(150px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    .card span {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }}
    .card strong {{
      display: block;
      font-size: 26px;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      margin-top: 16px;
      padding: 18px;
    }}
    h2 {{
      margin: 0 0 14px;
      font-size: 18px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }}
    th, td {{
      padding: 11px 10px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: middle;
    }}
    th {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
    }}
    .number {{ text-align: right; font-weight: 700; }}
    .bar-track {{
      height: 12px;
      background: #edf1f6;
      border-radius: 6px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: linear-gradient(90deg, var(--accent-soft), var(--accent));
    }}
    @media (max-width: 760px) {{
      header {{ padding: 22px 18px 14px; }}
      .cards {{ grid-template-columns: repeat(2, minmax(130px, 1fr)); }}
      th:nth-child(2), td:nth-child(2) {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Customer Churn Dashboard</h1>
    <p>Power BI-ready stakeholder view for retention planning.</p>
  </header>
  <main>
    <div class="cards">{card_html}</div>
    {''.join(sections)}
  </main>
</body>
</html>
"""

    dashboard_path = REPORTS_DIR / "dashboard.html"
    dashboard_path.write_text(html, encoding="utf-8")
    return str(dashboard_path)
