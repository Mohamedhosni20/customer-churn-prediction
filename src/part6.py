# Part 6 - Final evaluation, interpretation, confusion matrix, conclusion, GUI
# Owner: Seif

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

# Interpretation and Model Selection
#
# GridSearchCV selected Random Forest (200 trees, max depth 20) as the best
# model, with a mean cross-validation accuracy of 77.7%, ahead of XGBoost
# (76.4%) and Logistic Regression (75.3%). On the held-out test set, Random
# Forest achieved 76.8% accuracy, a 59.9% F1-score, and a ROC-AUC of 82.2%.
#
# The model identified 65.2% of the customers who churned (recall), and its
# precision was 55.3%. We selected it because it had the highest cross-
# validation accuracy, which is the metric used in GridSearchCV. The trade-off
# is that it misses about one third of the churners. If catching as many
# churners as possible matters more than overall accuracy, recall or F1-score
# would be a better selection metric.

ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test,
                                      display_labels=['Stayed', 'Churned'], cmap='Blues')
plt.title('Confusion Matrix - Tuned Model')
plt.show()

# This project developed a machine learning approach for predicting customer
# churn using the IBM Telco Customer Churn dataset. We cleaned and prepared
# the data, converted categorical features into numeric values, scaled numeric
# features, and addressed class imbalance during model training. We compared
# Logistic Regression, Decision Tree, Naive Bayes, Random Forest, and XGBoost
# against a baseline, then used GridSearchCV to tune model parameters.
#
# GridSearchCV selected Random Forest, which achieved 76.8% accuracy, 55.3%
# precision, 65.2% recall, an F1-score of 59.9%, and a ROC-AUC of 82.2% on the
# held-out test set. It identified about two thirds of the customers who
# churned, and some customers flagged as likely to churn remained with the
# service. The model could help a business choose customers for retention
# efforts, while the right balance between missed churners and false alarms
# depends on the cost of each. A simple GUI lets the user try the models on a
# new customer.
#
# The dataset represents a fictional telecom company, so results may differ
# for real businesses or other customer populations. Future work could
# evaluate the model on newer company data and adjust its decision threshold
# to fit the business's retention goals.

# ---------------- GUI ----------------
# Needs gradio. In Colab, run this once before: !pip install -q gradio
import gradio as gr

# Models the user can choose from (the tuned model is the default)
gui_models = {'Best model (GridSearchCV)': best_model}
gui_models.update({name: m for name, m in trained_models.items() if name != 'Baseline'})


def predict_churn(model_name, *values):
    customer = dict(zip(X.columns, values))
    customer['SeniorCitizen'] = 1 if customer['SeniorCitizen'] == 'Yes' else 0

    # Keep the answers consistent with each other, like in the dataset
    if customer['PhoneService'] == 'No':
        customer['MultipleLines'] = 'No phone service'
    elif customer['MultipleLines'] == 'No phone service':
        customer['MultipleLines'] = 'No'

    for service in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']:
        if customer['InternetService'] == 'No':
            customer[service] = 'No internet service'
        elif customer[service] == 'No internet service':
            customer[service] = 'No'

    # If total charges are left at 0, estimate them
    if not customer['TotalCharges']:
        customer['TotalCharges'] = customer['tenure'] * customer['MonthlyCharges']

    row = pd.DataFrame([customer])[X.columns]
    model = gui_models[model_name]
    probability = float(model.predict_proba(row)[0, 1])
    if model.predict(row)[0] == 1:
        verdict = 'This customer is likely to LEAVE'
    else:
        verdict = 'This customer is likely to STAY'
    return verdict, {'Churn': probability, 'Stay': 1 - probability}


def make_input(column):
    """Create the right input box for each column."""
    if column == 'SeniorCitizen':
        return gr.Radio(['No', 'Yes'], value='No', label=column)
    if column == 'tenure':
        return gr.Slider(0, 72, value=12, step=1, label='tenure (months)')
    if column == 'MonthlyCharges':
        return gr.Slider(18, 120, value=70, step=0.5, label=column)
    if column == 'TotalCharges':
        return gr.Number(value=0, label='TotalCharges (0 = tenure x MonthlyCharges)')
    options = sorted(X[column].unique().tolist())
    return gr.Dropdown(options, value=X[column].mode()[0], label=column)


with gr.Blocks(title='Customer Churn Prediction') as demo:
    gr.Markdown('# Customer Churn Prediction')
    model_choice = gr.Dropdown(list(gui_models), value='Best model (GridSearchCV)', label='Model')

    # Show the inputs in 3 columns, but keep them in the same order as X
    boxes = {}
    groups = {
        'Customer': ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure'],
        'Services': ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                     'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'],
        'Billing': ['Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges']
    }
    with gr.Row():
        for title, columns in groups.items():
            with gr.Column(min_width=240):
                gr.Markdown(f'### {title}')
                for column in columns:
                    boxes[column] = make_input(column)

    button = gr.Button('Predict', variant='primary')
    verdict_box = gr.Textbox(label='Result')
    probability_box = gr.Label(label='Probability')

    inputs = [model_choice] + [boxes[column] for column in X.columns]
    button.click(predict_churn, inputs=inputs, outputs=[verdict_box, probability_box])

demo.launch()
