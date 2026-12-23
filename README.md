# Customer Churn Prediction

A machine learning team project that predicts whether a telecom customer will leave the service (churn), using the IBM Telco Customer Churn dataset.

We clean and explore the data, compare five classification models (Logistic Regression, Decision Tree, Naive Bayes, Random Forest, XGBoost) against a baseline, tune them with GridSearchCV, and evaluate the best model on a held-out test set. A simple Gradio GUI predicts churn for a new customer.

## Notebook

The project notebook on Google Colab:
https://colab.research.google.com/drive/1v7Yq2ICWvU0QR0KyTkRyQ4ctbN08owYB?usp=sharing

## Team

| Part | File | What it covers | Owner |
|------|------|----------------|-------|
| 1 | `src/part1.py` | Imports, data loading, data cleaning, churn distribution | Hoss |
| 2 | `src/part2.py` | EDA: churn by contract and by customer categories | 3wad |
| 3 | `src/part3.py` | Correlation heatmap, features/target split, preprocessing pipeline | Mariam |
| 4 | `src/part4.py` | Model definitions (including Random Forest), training and comparison | Hanna |
| 5 | `src/part5.py` | ROC curves and GridSearchCV hyperparameter tuning | May |
| 6 | `src/part6.py` | Final evaluation, interpretation, confusion matrix, conclusion, GUI | Seif |

**Repository owner and coordinator:** Hoss (repository setup, code review and merging)

## Dataset

IBM Telco Customer Churn, loaded directly from:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

Target: `Churn` (Yes / No).

## How to run

The parts share variables, so they must run in order from part 1 to part 6.

```bash
pip install -r requirements.txt
```

Run all parts in one go (Python):

```python
import glob

ns = {}
for f in sorted(glob.glob("src/part*.py")):
    exec(compile(open(f, encoding="utf-8").read(), f, "exec"), ns)
```

Or in Google Colab / Jupyter: paste each part into its own cell, in order.

## Models

- Baseline (most frequent class)
- Logistic Regression
- Decision Tree
- Naive Bayes
- Random Forest (bonus model)
- XGBoost (bonus model)

## Workflow

Each member works on their own branch (`part-N-name`), commits only their own file, and opens a Pull Request into `main`.
