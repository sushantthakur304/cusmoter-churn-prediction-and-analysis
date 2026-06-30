# Power BI DAX Measures

Create these measures after loading `powerbi/customer_churn_cleaned.csv` into Power BI Desktop.

```DAX
Total Customers = COUNTROWS(customer_churn_cleaned)
```

```DAX
Churned Customers =
CALCULATE(
    COUNTROWS(customer_churn_cleaned),
    customer_churn_cleaned[churn] = "Yes"
)
```

```DAX
Retained Customers =
CALCULATE(
    COUNTROWS(customer_churn_cleaned),
    customer_churn_cleaned[churn] = "No"
)
```

```DAX
Churn Rate =
DIVIDE([Churned Customers], [Total Customers])
```

```DAX
Average Tenure = AVERAGE(customer_churn_cleaned[tenure])
```

```DAX
Average Monthly Charges = AVERAGE(customer_churn_cleaned[monthly_charges])
```

```DAX
Estimated Monthly Revenue at Risk =
CALCULATE(
    SUM(customer_churn_cleaned[monthly_charges]),
    customer_churn_cleaned[churn] = "Yes"
)
```
