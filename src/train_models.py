import json, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .config import PROCESSED_DATA, FEATURE_COLS, TARGET_COL, PROJECT_ROOT

def load_data():
    df = pd.read_csv(PROCESSED_DATA)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y

def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "logreg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]),
        "knn": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(5))]),
        "svc": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True))]),
        "decision_tree": DecisionTreeClassifier(),
        "random_forest": RandomForestClassifier(n_estimators=200),
        "gb": GradientBoostingClassifier(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }

        joblib.dump(model, PROJECT_ROOT / f"models/{name}.joblib")
        results[name] = metrics

    with open(PROJECT_ROOT / "reports/model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Training complete. Results saved.")

if __name__ == "__main__":
    main()
