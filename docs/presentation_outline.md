# Presentation Outline

## Slide 1: Title

Customer Churn Prediction and Analysis

## Slide 2: Problem Statement

Telecom companies lose revenue when customers discontinue service. The project predicts churn and identifies major churn drivers.

## Slide 3: Dataset

- 7,043 telecom customer records
- Customer demographics
- Service and subscription details
- Billing information
- Churn target variable

## Slide 4: Data Cleaning

- Standardized columns
- Filled missing numeric values with median
- Filled missing categorical values with mode
- Removed outliers using NumPy percentile-based IQR

## Slide 5: Exploratory Data Analysis

- Churn distribution
- Churn by region
- Churn by age group
- Churn by subscription plan
- Churn by contract type

## Slide 6: Model

- Logistic regression
- One-hot encoding for categorical features
- Standard scaling for numeric features
- Train-test split with stratification

## Slide 7: Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

## Slide 8: Dashboard

- KPI cards
- Churn by region
- Churn by age group
- Churn by subscription plan
- Filters for stakeholder exploration

## Slide 9: Business Recommendations

- Target month-to-month users with contract upgrade offers
- Improve support for customers with repeated service tickets
- Create region-specific retention campaigns
- Monitor premium-plan churn due to pricing sensitivity
