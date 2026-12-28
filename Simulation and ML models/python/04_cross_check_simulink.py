#!/usr/bin/env python3
"""
Independent check: train on Python-simulated runs, test on Simulink runs.

The final settings from results/metrics_summary.json are used unchanged, and no
Simulink data is used for training or tuning. Simulink runs follow the same class
order as the Python runs: 1-40 normal, 41-80 open switch, 81-120 capacitor
degradation, 121-160 sensor fault.
"""

import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)

spec = importlib.util.spec_from_file_location("train", os.path.join(HERE, "03_train_and_evaluate.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def main():
    cols = train.FEATURE_COLS
    py = pd.read_csv(os.path.join(BASE, "data", "features.csv"))
    sl = pd.read_csv(os.path.join(BASE, "data", "features_simulink.csv"))
    with open(os.path.join(BASE, "results", "metrics_summary.json")) as f:
        best = {k: v["best_params"] for k, v in json.load(f)["models"].items()}

    train_mask, _ = train.stratified_run_split(py)
    x_train, y_train = py.loc[train_mask, cols].to_numpy(), py.loc[train_mask, "label"].to_numpy()
    x_test, y_test = sl[cols].to_numpy(), sl["label"].to_numpy()
    scaler = train.StandardScalerNP().fit(x_train)
    xs_train, xs_test = scaler.transform(x_train), scaler.transform(x_test)

    b, r, s, m = (best[k] for k in ("Conventional Baseline", "Random Forest", "RBF-SVM", "MLP Neural Net"))
    preds = {
        "Conventional Baseline": train.ThresholdBaseline(b["tau_d"], b["tau_vpp"]).predict(sl),
        "Random Forest": train.RandomForestNP(r["n_estimators"], r["max_depth"], r["min_samples_leaf"])
        .fit(x_train, y_train).predict(x_test),
        "RBF-SVM": train.RBFKernelSVM(s["C"], s["gamma"]).fit(xs_train, y_train).predict(xs_test),
        "MLP Neural Net": train.MLPClassifierNP(m["hidden_units"], m["alpha"]).fit(xs_train, y_train).predict(xs_test),
    }

    results = {}
    for name, p in preds.items():
        res = train.evaluate_predictions(y_test, p, np.zeros(len(sl)))
        results[name] = {k: res[k] for k in ("accuracy", "macro_f1", "far_all_normal", "per_class", "confusion_matrix")}
        print(f"{name:22s} | Acc: {res['accuracy']:.4f} | Macro-F1: {res['macro_f1']:.4f} | "
              f"False alarms: {res['far_all_normal']:.4f}")
    with open(os.path.join(BASE, "results", "simulink_cross_check.json"), "w") as f:
        json.dump({"test_windows": len(sl), "models": results}, f, indent=2)


if __name__ == "__main__":
    main()
