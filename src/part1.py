# ============================================================
# Part 1 of 6 - Intro, imports, data loading, data cleaning, churn distribution
# Owner: Hoss
# Run order: first block (no dependencies).
# ============================================================

# %% [markdown]
# # Customer Churn Prediction
# Project Overview
# This project predicts whether a telecom customer is likely to leave the service. The target is Churn (Yes or No). We will inspect and prepare the data, compare classification models, tune settings with GridSearchCV, and evaluate the final model.
# Bonus model: XGBoost is included as an upgraded tree-based model. Install the xgboost package in the notebook environment before running the imports (pip install xgboost).

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.base import clone

sns.set_theme(style='whitegrid')

# %% [markdown]
# #Data Loading

# %%
data_url = (
    'https://raw.githubusercontent.com/IBM/'
    'telco-customer-churn-on-icp4d/master/data/'
    'Telco-Customer-Churn.csv'
)

df = pd.read_csv(data_url)
df.head()

# %%
df.shape

# %%
df.info()

# %%
# Convert TotalCharges from text to numeric; blank or invalid values become NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.head()

# %% [markdown]
# #Data Cleaning

# %%
df.isnull().sum()

# %%
missing_total = df['TotalCharges'].isna()

print(df.loc[missing_total, 'tenure'].value_counts())

# %%
df.loc[missing_total & (df['tenure'] == 0), 'TotalCharges'] = 0

print(df.isnull().sum())

# %%
# Check and remove exact duplicate rows
duplicate_count = df.duplicated().sum()
print('Duplicate rows:', duplicate_count)
df = df.drop_duplicates().copy()

# Customer ID identifies records and is not a useful predictive signal
print('Unique customer IDs:', df['customerID'].nunique())
df = df.drop(columns=['customerID'])

# %% [markdown]
# #Exploratory Data Analysis (EDA)

# %%
df.describe(include="all").T

# %%
# Examine the churn class distribution
print(df['Churn'].value_counts())
print((df['Churn'].value_counts(normalize=True) * 100).round(1))
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Churn', hue='Churn', legend=False, palette='Set2')
plt.title('Customer Churn Distribution')
plt.xlabel('Churned')
plt.ylabel('Number of Customers')
plt.show()
