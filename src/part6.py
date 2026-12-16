# ============================================================
# Part 6 of 6 - Final evaluation, interpretation, confusion matrix, conclusion
# Owner: Seif
# Run order: needs parts 1-5 to run first (shared variables).
# ============================================================

# %% [markdown]
# #Final Model Evaluation

# %%
# Evaluate the tuned model on the held-out test set
best_model = grid_search.best_estimator_

model_name = type(best_model.named_steps['model']).__name__
print('Best Model:', model_name)

final_predictions = best_model.predict(X_test)
final_probabilities = best_model.predict_proba(X_test)[:, 1]

print(classification_report(
    y_test,
    final_predictions,
    target_names=['Stayed', 'Churned']
))
print('Accuracy:', round(accuracy_score(y_test, final_predictions), 3))
print('Precision:', round(precision_score(y_test, final_predictions), 3))
print('Recall:', round(recall_score(y_test, final_predictions), 3))
print('F1-Score:', round(f1_score(y_test, final_predictions), 3))
print('ROC-AUC:', round(roc_auc_score(y_test, final_probabilities), 3))

# %% [markdown]
# Interpretation and Model Selection
#
# GridSearchCV selected XGBoost as the best model, with a mean cross-validation accuracy of 76.7%. On the held-out test set, XGBoost achieved 75.4% accuracy, a 62.1% F1-score, and a ROC-AUC of 84.1%.
#
# The model identified 75.9% of the customers who churned (recall). Its precision was 52.5%, meaning that about half of the customers predicted to churn actually left the service. We selected XGBoost because it had the highest cross-validation accuracy among the tested settings, while also achieving strong recall and ROC-AUC. The 76.7% cross-validation accuracy is the average across the training folds; 75.4% is the result on the separate test set.

# %%
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test,
                                      display_labels=['Stayed', 'Churned'], cmap='Blues')
plt.title('Confusion Matrix - Tuned Model')
plt.show()

# %% [markdown]
# #Conclusion

# %% [markdown]
# This project developed a machine learning approach for predicting customer churn using the IBM Telco Customer Churn dataset. We cleaned and prepared the data, converted categorical features into numeric values, scaled numeric features, and addressed class imbalance during model training. We compared Logistic Regression, Decision Tree, Naive Bayes, and XGBoost using classification metrics, then used GridSearchCV to tune model parameters.
#
# GridSearchCV selected XGBoost, which achieved 75.4% accuracy, 52.5% precision, 75.9% recall, an F1-score of 62.1%, and a ROC-AUC of 84.1% on the held-out test set. Its recall indicates that it identified about three quarters of the customers who churned, although some customers flagged as likely to churn remained with the service. These results suggest that the model could help a business identify customers for retention efforts, while the appropriate balance between missed churners and false alarms would depend on the cost of each.
#
# The dataset represents a fictional telecom company, so results may differ for real businesses or other customer populations. Future work could evaluate the model on newer company data and adjust its decision threshold to fit the business's retention goals.
