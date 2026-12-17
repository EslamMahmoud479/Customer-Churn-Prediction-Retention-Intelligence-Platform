"""Train and save the deployment model using the project's documented workflow."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Data" / "churn_preprocessed.csv"
MODEL_PATH = ROOT / "model" / "churn_model.joblib"
THRESHOLD = 0.4512  # selected in notebooks/Churn_Modeling.ipynb

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Keep the Data folder from the supplied project."
        )

    data = pd.read_csv(DATA_PATH)
    if "Churn" not in data:
        raise ValueError("The processed dataset must contain the target column 'Churn'.")

    X = data.drop(columns="Churn")
    y = data["Churn"].astype(int)
    feature_names = X.columns.tolist()

    # Same stratified 60/20/20 split and random_state as the modeling notebook.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, random_state=42
    )
    weights = compute_sample_weight(class_weight="balanced", y=y_train)
    model.fit(X_train_scaled, y_train, sample_weight=weights)

    test_prob = model.predict_proba(X_test_scaled)[:, 1]
    test_pred = (test_prob >= THRESHOLD).astype(int)
    metrics = {
        "threshold": THRESHOLD,
        "test_f1": float(f1_score(y_test, test_pred)),
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_rows": int(len(y_test)),
        "features": int(len(feature_names)),
        "churn_rate": float(y.mean()),
        "model_name": "HistGradientBoostingClassifier (class-weighted)",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "scaler": scaler, "feature_names": feature_names,
         "threshold": THRESHOLD, "metrics": metrics},
        MODEL_PATH
    )
    (MODEL_PATH.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODEL_PATH}")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
