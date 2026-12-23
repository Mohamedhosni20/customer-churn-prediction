# Part 4 - Model definitions, training and comparison (includes Random Forest)
# Owner: Hanna

# Course models plus Random Forest and XGBoost as tree-based bonus models
# DummyClassifier is included only as a simple baseline
#في الأول بنحسب وزن فئة العملاء اللي تركوا الخدمة
positive_count = y_train.sum()
negative_count = len(y_train) - positive_count
churn_weight = negative_count / positive_count

models = {
    'Baseline': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', criterion='entropy', random_state=42),
    'Naive Bayes': GaussianNB(),
    # Random Forest: many decision trees, each trained on a random sample, then they vote
    'Random Forest (Bonus)': RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ),
    'XGBoost (Bonus)': XGBClassifier(
        eval_metric='logloss',
        scale_pos_weight=churn_weight,
        random_state=42,
        n_jobs=1
    )
}

# Train and compare models using the same preprocessing and training split
results = []
trained_models = {}

for name, model in models.items():
    model_pipeline = Pipeline(steps=[('preprocessor', clone(preprocessor)), ('model', model)])
    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_test)
    probabilities = model_pipeline.predict_proba(X_test)[:, 1]
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions, zero_division=0),
        'Recall': recall_score(y_test, predictions, zero_division=0),
        'F1-Score': f1_score(y_test, predictions, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, probabilities)
    })
    trained_models[name] = model_pipeline

results_df = pd.DataFrame(results).sort_values('F1-Score', ascending=False)
print(results_df)

# Compare model scores visually
results_long = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
plt.figure(figsize=(14, 6))
sns.barplot(data=results_long, x='Model', y='Score', hue='Metric')
plt.title('Classification Model Comparison')
plt.xticks(rotation=35, ha='right')
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
