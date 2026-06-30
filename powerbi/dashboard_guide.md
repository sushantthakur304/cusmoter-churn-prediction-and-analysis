# Power BI Dashboard Guide

## Data To Load

Load these CSV files from the `powerbi` folder:

- `customer_churn_cleaned.csv`
- `churn_by_region.csv`
- `churn_by_age_group.csv`
- `churn_by_subscription_plan.csv`
- `churn_by_region_and_plan.csv`
- `feature_importance.csv` after model training

## Dashboard Layout

Page title: Customer Churn Analysis Dashboard

Top KPI cards:

- Total Customers
- Churned Customers
- Churn Rate
- Average Monthly Charges
- Estimated Monthly Revenue at Risk

Main visuals:

- Clustered bar chart: `region` vs `Churn Rate`
- Clustered bar chart: `age_group` vs `Churn Rate`
- Clustered bar chart: `subscription_plan` vs `Churn Rate`
- Matrix heatmap: rows = `region`, columns = `subscription_plan`, values = `Churn Rate`
- Bar chart: top positive features from `feature_importance.csv`

Slicers:

- Region
- Age Group
- Subscription Plan
- Contract Type
- Internet Service

Business stakeholder insight panel:

- Highest-risk regions and plans should be prioritized for retention offers.
- Month-to-month customers need contract upgrade campaigns.
- High monthly charge customers with support tickets are strong churn-risk targets.
- Longer-tenure customers are more stable and can be used for loyalty campaign design.
