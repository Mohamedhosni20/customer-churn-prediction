# Part 1 - Imports, data loading, data cleaning, churn distribution
# Owner: Hoss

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
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.base import clone

sns.set_theme(style='whitegrid')

data_url = (
    'https://raw.githubusercontent.com/IBM/'
    'telco-customer-churn-on-icp4d/master/data/'
    'Telco-Customer-Churn.csv'
)

df = pd.read_csv(data_url)
print(df.head())

print(df.shape)

df.info()

# Convert TotalCharges from text to numeric; blank or invalid values become NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df.head())

print(df.isnull().sum())

missing_total = df['TotalCharges'].isna()

print(df.loc[missing_total, 'tenure'].value_counts())

df.loc[missing_total & (df['tenure'] == 0), 'TotalCharges'] = 0

print(df.isnull().sum())

# Check and remove exact duplicate rows
duplicate_count = df.duplicated().sum()
print('Duplicate rows:', duplicate_count)
df = df.drop_duplicates().copy()

# Customer ID identifies records and is not a useful predictive signal
print('Unique customer IDs:', df['customerID'].nunique())
df = df.drop(columns=['customerID'])

print(df.describe(include="all").T)

# Examine the churn class distribution
print(df['Churn'].value_counts())
print((df['Churn'].value_counts(normalize=True) * 100).round(1))
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='Churn', hue='Churn', legend=False, palette='Set2')
plt.title('Customer Churn Distribution')
plt.xlabel('Churned')
plt.ylabel('Number of Customers')
plt.show()
