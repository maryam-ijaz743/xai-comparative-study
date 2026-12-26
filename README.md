# Explainable AI (XAI) Comparative Study — Credit Risk

A comparative study of **Random Forest** and **XGBoost** on the Credit Risk Dataset, paired with global (**SHAP**) and local (**LIME**) explainability techniques, deployed through an interactive **Streamlit** dashboard.

## Dataset & Preprocessing
- **Dataset:** Credit Risk Dataset (`data/credit_risk_dataset.csv`)
- **Train / Test Split:** `25,932` train rows / `6,484` test rows (`22` features)
- **Pipeline:** `src/preprocess.py`

## Model Performance
| Model | Accuracy | ROC-AUC |
| :--- | :---: | :---: |
| Random Forest | `0.9332` | `0.9316` |
| **XGBoost** | **`0.9349`** | **`0.9364`** |

## Explainability Findings
- **Global Explanation (SHAP):** `loan_percent_income`, `loan_int_rate`, and `person_income` are the strongest overall drivers of credit risk predictions.
- **Local Explanation (LIME — Row 0):** Explains an individual applicant prediction (`Low Risk: 0.63` vs `High Risk: 0.37`), highlighting `loan_int_rate` (`15.68`) as pushing toward higher risk while absent high-risk loan grades lower it.

## Dashboard & Visuals
### Global SHAP Summary
![SHAP Summary](results/shap_summary.png)

### Streamlit Dashboard Screenshots
![Dashboard Overview](assets/dashboard_top.png)
![LIME Local Explanation](assets/lime_row0.png)

## Project Structure
```text
xai-comparative-study/
├── assets/             # dashboard_top.png, lime_row0.png
├── data/               # credit_risk_dataset.csv
├── notebooks/          # 01_eda.ipynb
├── results/            # shap_summary.png, lime_row0.html
├── src/                # preprocess, train_baseline, train_xgboost, explain_shap, explain_lime
├── app.py              # Streamlit dashboard
├── requirements.txt
└── README.md