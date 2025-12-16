import os
from pathlib import Path

# Define folder structure
folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "reports/figures",
]

files_content = {
    "README.md": "# Cardiovascular Disease – ML Models\n",
    "requirements.txt": "pandas\nnumpy\nscikit-learn\nmatplotlib\nseaborn\njupyter\njoblib\n",
    ".gitignore": """__pycache__/
*.pyc
*.pyo
*.pyd
.env
.venv
venv/
.ipynb_checkpoints/
data/raw/
data/processed/
models/
.DS_Store
Thumbs.db
""",
    "src/__init__.py": "",
    "src/config.py": """from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA = DATA_DIR / 'raw' / 'cardio_train.csv'
PROCESSED_DATA = DATA_DIR / 'processed' / 'cardio_clean.csv'
FEATURE_COLS = [
    'age','height','weight','gender','ap_hi','ap_lo',
    'cholesterol','gluc','smoke','alco','active'
]
TARGET_COL = 'cardio'
""",
    "src/data_preprocessing.py": """import pandas as pd
from .config import RAW_DATA, PROCESSED_DATA, FEATURE_COLS, TARGET_COL

def main():
    df = pd.read_csv(RAW_DATA, sep=';')

    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    df['age'] = (df['age'] / 365).round(1)
    df = df[(df['ap_hi'] > 50) & (df['ap_hi'] < 260)]
    df = df[(df['ap_lo'] > 30) & (df['ap_lo'] < 200)]
    df = df[df['ap_hi'] >= df['ap_lo']]

    df['bmi'] = df['weight'] / (df['height'] / 100)**2

    df.to_csv(PROCESSED_DATA, index=False)
    print("Saved processed data:", PROCESSED_DATA)

if __name__ == "__main__":
    main()
""",
    "src/train_models.py": """import json, joblib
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
""",
}

# --------------------------------------------------------------

def create_project():
    print("\nCreating project folders...")
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
        print(f"✓ {folder}")

    print("\nCreating files...")
    for filepath, content in files_content.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"✓ {filepath}")

    print("\nProject skeleton created successfully!")

# Run function
create_project()
