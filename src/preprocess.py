import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess(path="data/credit_risk_dataset.csv"):
    df = pd.read_csv(path).drop_duplicates()

    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    X = pd.get_dummies(df.drop(columns=["loan_status"]), drop_first=True)
    y = df["loan_status"]

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess()
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)