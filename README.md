# Credit Risk Modeling with Explainable Machine Learning  
This project is a complete credit risk prediction pipeline that I built as part of an academic assignment.  
My main goal was not only to build a model that predicts loan default, but also to understand *how* the model makes its decisions.

I used the German Credit dataset (UCI) and applied XGBoost for classification, along with SHAP and LIME for interpretability.

---

## 📌 Project Overview  
Financial datasets are sensitive, so explainability is extremely important.  
In this project, I tried to recreate a simple version of the workflow used in real banking systems:

- Build a model that predicts whether a customer will default  
- Tune the model using cross-validation  
- Explain global feature importance (SHAP)  
- Explain individual loan decisions (SHAP + LIME)  
- Check if any sensitive features show unwanted bias  

The final output shows both model performance and explanations that a loan officer or reviewer can understand.

---

## 🛠️ Tools & Libraries Used
- Python  
- XGBoost  
- Scikit-learn  
- SHAP  
- LIME  
- Matplotlib / Seaborn  
- Pandas / NumPy  

---

## 📂 Project Structure

```
get_labelled_german.py      --> prepares the dataset with a clean target column
credit_risk_full.py         --> full ML pipeline (XGBoost + SHAP + LIME + fairness)
german_credit_data_labeled.csv
outputs/
    shap_summary.png
    xgb_importance.png
    shap_waterfall_<id>.png
    shap_dependence_age.png
    shap_dependence_personal_status_sex.png
    local_case_<id>.txt
    report_summary.txt
```

---

## 🎯 Main Steps Completed

### ✔ 1. Data Preparation  
The original UCI dataset doesn't have a clean target column, so I created a labeled version where:  
- 0 = non-default  
- 1 = default  

All categorical and numeric features were cleaned and encoded.

### ✔ 2. Model Training  
I used XGBoost because it performs well for tabular data.  
The model was tuned using GridSearchCV with ROC-AUC as the scoring metric.

### ✔ 3. Performance Metrics  
On the test set:  
- **AUC:** ~0.79  
- **F1-Score:** ~0.54  
- **Accuracy:** ~0.77  

These numbers are typical for this dataset.

### ✔ 4. Global Interpretability (SHAP)  
SHAP summary plot helped identify the most important features.  
The top drivers were usually:  
- loan duration  
- credit amount  
- personal_status_sex  

### ✔ 5. Local Interpretability (SHAP + LIME)  
I selected 5 sample customers:
- 3 high-risk  
- 2 low-risk  

For each one, I saved both a SHAP waterfall plot and a LIME explanation file.

### ✔ 6. Fairness / Bias Check  
I checked SHAP dependence plots for:
- age  
- personal_status_sex  

Some slight patterns were visible, which is common for this dataset.

---

## 📊 Outputs  
All visual explanations and text explanations are stored inside the `outputs/` folder.

- Global SHAP summary + feature importance  
- SHAP waterfall plots (per customer)  
- LIME text explanations  
- Bias analysis plots  
- A full summary report  

---

## 🧠 What I Learned  
- How to combine ML models with explainability tools  
- How SHAP works for both global and local prediction analysis  
- How LIME explains individual decisions  
- How fairness patterns can be checked visually  
- How credit scoring systems balance performance and interpretability  

---

## 📬 Contact  
If you have feedback or suggestions, feel free to reach out.  
I'm still learning and always open to improving this project!

