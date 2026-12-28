#!/usr/bin/env python3
"""
Reference scikit-learn Implementation (for local laptop / Google Colab with scikit-learn installed)
Uses the exact same data/features.csv, run-level GroupShuffleSplit, StratifiedGroupKFold,
Pipeline(StandardScaler + Classifier), and GridSearchCV as 03_train_and_evaluate.py.
"""

import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

FEATURE_COLS = [
    "vout_mean", "vout_std", "vout_pp", "vout_rms_ac", "vout_skew", "vout_kurt",
    "iL_mean", "iL_std", "iL_pp", "iL_min", "iL_zero_frac",
    "vin_mean", "duty_mean", "duty_std", "duty_sat_frac",
    "vout_fft_20k", "vout_fft_40k", "vout_fft_60k", "iL_fft_20k",
    "duty_residual", "abs_duty_residual", "esr_proxy"
]

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_csv(os.path.join(base_dir, "data", "features.csv"))

    X = df[FEATURE_COLS]
    y = df["label"]
    groups = df["run_id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    cv = StratifiedGroupKFold(n_splits=4)

    models = {
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=60, random_state=42))]),
            {"clf__max_depth": [4, 6, 10], "clf__min_samples_leaf": [2, 5]},
        ),
        "RBF-SVM": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", random_state=42))]),
            {"clf__C": [1.0, 10.0, 50.0], "clf__gamma": ["scale", 0.02, 0.05, 0.1]},
        ),
        "MLP Neural Net": (
            Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(max_iter=400, random_state=42))]),
            {"clf__hidden_layer_sizes": [(16,), (32,)], "clf__alpha": [1e-3, 1e-2]},
        ),
    }

    for name, (pipe, grid) in models.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_train, y_train, groups=g_train)
        preds = gs.predict(X_test)
        print(f"\n=== {name} (Best CV F1: {gs.best_score_:.4f}, Params: {gs.best_params_}) ===")
        print(confusion_matrix(y_test, preds))
        print(classification_report(y_test, preds, target_names=["Normal", "Open-Switch", "Cap Degrad.", "Sensor Fault"]))

if __name__ == "__main__":
    main()
