import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from src.preprocess import load_and_preprocess

X_train, X_test, y_train, y_test = load_and_preprocess()

model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    eval_metric="logloss",
)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("results/shap_summary.png", dpi=200)
print("Saved results/shap_summary.png")