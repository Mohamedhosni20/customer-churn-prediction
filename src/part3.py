# ============================================================
# Part 3 of 6 - EDA correlation heatmap + features/target split + preprocessing pipeline
# Owner: Mariam
# Run order: needs parts 1-2 to run first (shared variables).
# ============================================================

# %%
# Correlations among numeric features and the churn target
df_corr = df.copy()
df_corr['ChurnFlag'] = df_corr['Churn'].map({'No': 0, 'Yes': 1})

correlation_matrix = df_corr.select_dtypes(include='number').corr()

plt.figure(figsize=(9, 7))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    center=0,
    fmt='.2f',
    square=True
)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# %% [markdown]
# #Preparing Features and Target

# %%
# Encode the target as 1 = churned and 0 = stayed
X = df.drop(columns=['Churn'])
y = df['Churn'].map({'No': 0, 'Yes': 1})

# Use a stratified split to preserve the churn ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=['number']).columns.tolist()
print('Numeric features:', numeric_features)
print('Categorical features:', categorical_features)

# %%
# Impute missing values, scale numeric features, and one-hot encode categories
numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=['number']).columns.tolist()

numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('numeric', numeric_pipeline, numeric_features),
    ('categorical', categorical_pipeline, categorical_features)
], sparse_threshold=0)
