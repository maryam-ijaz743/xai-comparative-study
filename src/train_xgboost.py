from sklearn.metrics import accuracy_score, roc_auc_score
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

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print("XGBoost Accuracy:", round(accuracy_score(y_test, preds), 4))
print("XGBoost ROC-AUC:", round(roc_auc_score(y_test, probs), 4))