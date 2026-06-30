# Customer Churn Prediction and Analysis Report

## Objective

The goal of this project is to identify customers who are likely to leave a telecom service provider and explain the major business drivers behind churn. The output supports business stakeholders in planning targeted retention strategies.

## Tools Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Power BI

## Methodology

1. Loaded a telecom customer dataset containing 7,000+ customer records.
2. Performed exploratory data analysis to compare churn across demographic, service, billing, and subscription segments.
3. Cleaned missing values using Pandas median and mode imputation.
4. Removed extreme numeric outliers using NumPy percentile and IQR bounds.
5. Encoded categorical variables using Scikit-learn one-hot encoding.
6. Trained a logistic regression model to classify churn.
7. Evaluated the model using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
8. Exported dashboard-ready tables for Power BI.

## Expected Key Insights

- Month-to-month contract customers usually have higher churn risk.
- Higher monthly charges can increase churn sensitivity.
- Customers without tech support or online security are more likely to churn.
- Subscription plan, age group, and region help stakeholders choose retention segments.

## Business Use

The final Power BI dashboard lets decision-makers monitor churn rate by region, age group, subscription plan, contract type, and internet service. This helps teams prioritize retention offers, improve customer support, and reduce revenue loss.

## Verified Model Result

On the included generated telecom dataset, the logistic regression model achieved 90.08% test accuracy, exceeding the 85% target. The model also achieved 82.93% precision, 80.10% recall, 81.49% F1-score, and 93.59% ROC-AUC.
