# ============================================================
# Part 5 of 6 - ROC curves + GridSearchCV hyperparameter tuning
# Owner: May
# Run order: needs parts 1-4 to run first (shared variables).
# ============================================================

# %%
# Compare ROC curves for all trained models
fig, axis = plt.subplots(figsize=(8, 7))

for name, fitted_model in trained_models.items():
    RocCurveDisplay.from_estimator(
        fitted_model,
        X_test,
        y_test,
        name=name,
        ax=axis
    )

axis.plot(
    [0, 1],
    [0, 1],
    linestyle='--',
    color='gray',
    label='Random Guess'
)

axis.set_title('ROC Curve Comparison - Classification Models')
axis.legend(loc='lower right')
plt.show()

# %% [markdown]
# #Hyperparameter Tuning with GridSearchCV

# %%
# Tune the course models and XGBoost bonus model with cross-validation on the training data only
search_pipeline = Pipeline(steps=[
    ('preprocessor', clone(preprocessor)),
    ('model', LogisticRegression(max_iter=2000, class_weight='balanced'))
])

param_grid = [
    {
        'model': [LogisticRegression(max_iter=2000, class_weight='balanced')],
        'model__C': [0.1, 1, 10]
    },
    {
        'model': [DecisionTreeClassifier(class_weight='balanced', random_state=42)],
        'model__criterion': ['gini', 'entropy'],
        'model__max_depth': [None, 5, 10, 20],
        'model__min_samples_leaf': [1, 2, 5]
    },
    {
        'model': [GaussianNB()],
        'model__var_smoothing': [1e-9, 1e-8, 1e-7]
    },
    {
        'model': [XGBClassifier(eval_metric='logloss', scale_pos_weight=churn_weight, random_state=42, n_jobs=1)],
        'model__n_estimators': [100, 200],
        'model__max_depth': [3, 5],
        'model__learning_rate': [0.05, 0.1],
        'model__subsample': [0.8, 1.0]
    }
]

grid_search = GridSearchCV(
    search_pipeline,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)
print('Best model and parameters:', grid_search.best_params_)
print('Best cross-validation Accuracy:', round(grid_search.best_score_, 3))
