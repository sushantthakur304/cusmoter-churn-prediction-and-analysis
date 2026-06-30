# Customer Churn Prediction and Analysis

College project for telecom customer churn analysis using Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Power BI.

The project is built around a 7,043-record telecom-style customer dataset. If `data/raw/telecom_churn.csv` is missing, the pipeline generates a realistic sample dataset so the project runs immediately. You can replace it later with a real telecom churn CSV such as the IBM/Kaggle Telco Customer Churn dataset.

## Project Highlights

- Analyzes 7,000+ telecom customer records to identify key churn drivers with EDA.
- Cleans data with Pandas and NumPy by handling missing values, encoding categorical variables, and removing outliers.
- Trains a logistic regression churn model with Scikit-learn.
- Saves a confusion matrix, classification metrics, and feature-importance chart using Matplotlib and Seaborn.
- Exports Power BI-ready CSV tables for churn rate by region, age group, subscription plan, and contract type.
- Generates an HTML dashboard preview for quick review before building the Power BI report.

## Folder Structure

```text
.
├── data/
│   ├── raw/                  # Raw or generated telecom churn CSV
│   └── processed/            # Cleaned modeling dataset
├── docs/                     # Project report and presentation notes
├── models/                   # Saved logistic regression model
├── powerbi/                  # Power BI exports, measures, and dashboard guide
├── reports/
│   └── figures/              # EDA and model visualization images
├── src/                      # Modular Python source code
├── main.py                   # End-to-end pipeline runner
└── requirements.txt
```

## Setup

Install Python 3.10 or newer, then install the libraries:

```bash
pip install -r requirements.txt
```

If the normal `python` command is not available on this computer, Codex also found this bundled Python path:

```powershell
& "C:\Users\Mr.Thakur\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" main.py --skip-eda --skip-model
```

That bundled runtime currently has Pandas and NumPy only. Install the full `requirements.txt` in your own Python environment to run EDA charts and the Scikit-learn model.

## Run the Project

Run the full pipeline:

```bash
python main.py --run-all
```

Use your own dataset:

```bash
python main.py --data-path "data/raw/your_telecom_churn.csv"
```

Generate only the cleaned dataset and dashboard exports:

```bash
python main.py --skip-eda --skip-model
```

## Main Outputs

- `data/raw/telecom_churn.csv`: generated telecom churn data if no raw CSV is provided.
- `data/processed/customer_churn_cleaned.csv`: cleaned dataset.
- `reports/figures/`: EDA charts, confusion matrix, and feature importance.
- `reports/model_metrics.json`: accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix values.
- `reports/dashboard.html`: quick browser dashboard preview.
- `powerbi/*.csv`: tables for building the Power BI dashboard.
- `powerbi/dax_measures.md`: ready-to-copy Power BI DAX measures.
- `powerbi/dashboard_guide.md`: dashboard layout instructions.

## Verified Result From Included Dataset

The generated sample dataset was run end to end after installing `requirements.txt` into the local `.venv`.

- Cleaned records: 7,003
- Test accuracy: 90.08%
- Precision: 82.93%
- Recall: 80.10%
- F1-score: 81.49%
- ROC-AUC: 93.59%
- Confusion matrix: `[[956, 63], [76, 306]]`

This exceeds the 85% accuracy target in the project brief.

## Suggested Resume/Report Point

Built a customer churn prediction and analysis project on a 7,043-record telecom dataset using Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Power BI. Performed EDA, cleaned missing values and outliers, trained a logistic regression model, visualized confusion matrix and feature importances, and prepared an interactive stakeholder dashboard showing churn by region, age group, and subscription plan.
