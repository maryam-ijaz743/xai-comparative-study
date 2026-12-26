from lime.lime_tabular import LimeTabularExplainer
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

explainer = LimeTabularExplainer(
    training_data=X_train.to_numpy(),
    feature_names=list(X_train.columns),
    class_names=["Low Risk", "High Risk"],
    mode="classification",
)

exp = explainer.explain_instance(
    data_row=X_test.iloc[0].to_numpy(),
    predict_fn=model.predict_proba,
    num_features=8,
)
exp.save_to_file("results/lime_row0.html")
print("Saved results/lime_row0.html")