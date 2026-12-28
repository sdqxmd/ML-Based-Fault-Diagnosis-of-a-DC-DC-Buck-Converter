#!/usr/bin/env python3
"""
Stages 4 & 5: Leak-Free Model Training, Fair Comparison & Evaluation Plots
Self-contained NumPy/SciPy implementation (zero scikit-learn dependency) so it
runs identically on any Python 3 environment.

Models compared on the exact same run-level 75/25 train/test split and 4-fold
Stratified Group K-Fold cross-validation:
  1. Conventional Non-AI Baseline (Physics Threshold + Residual Detector)
  2. Random Forest Classifier (Bootstrap-Aggregated CART Decision Trees)
  3. RBF-Kernel Multi-Class SVM (L2-Hinge One-vs-Rest via L-BFGS-B)
  4. Multi-Layer Perceptron (1-hidden-layer ReLU + Softmax via L-BFGS-B)
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLASS_NAMES = ["Normal", "Open-Switch", "Cap Degrad.", "Sensor Fault"]
FEATURE_COLS = [
    "vout_mean", "vout_std", "vout_pp", "vout_rms_ac", "vout_skew", "vout_kurt",
    "iL_mean", "iL_std", "iL_pp", "iL_min", "iL_zero_frac",
    "vin_mean", "duty_mean", "duty_std", "duty_sat_frac",
    "vout_fft_20k", "vout_fft_40k", "vout_fft_60k", "iL_fft_20k",
    "duty_residual", "abs_duty_residual", "esr_proxy"
]


# ---------------------------------------------------------------------------
# 1. Leak-Free Stratified Run-Level Split & Group K-Fold
# ---------------------------------------------------------------------------
def stratified_run_split(df, test_frac=0.25, seed=42):
    """Split by run_id stratified on (label, subtype) so zero windows leak."""
    rng = np.random.default_rng(seed)
    run_info = df[["run_id", "label", "subtype"]].drop_duplicates().sort_values("run_id")
    train_runs, test_runs = [], []
    for (_, _), grp in run_info.groupby(["label", "subtype"]):
        rids = grp["run_id"].to_numpy().copy()
        rng.shuffle(rids)
        n_test = max(1, int(round(len(rids) * test_frac)))
        test_runs.extend(rids[:n_test])
        train_runs.extend(rids[n_test:])
    train_mask = df["run_id"].isin(train_runs).to_numpy()
    test_mask = df["run_id"].isin(test_runs).to_numpy()
    return train_mask, test_mask


def stratified_group_kfold(df_train, n_splits=4, seed=42):
    """4-fold CV grouped by run_id, stratified by class label."""
    rng = np.random.default_rng(seed)
    run_info = df_train[["run_id", "label"]].drop_duplicates().sort_values("run_id")
    fold_map = {}
    for _, grp in run_info.groupby("label"):
        rids = grp["run_id"].to_numpy().copy()
        rng.shuffle(rids)
        for idx, rid in enumerate(rids):
            fold_map[rid] = idx % n_splits
    run_folds = df_train["run_id"].map(fold_map).to_numpy()
    folds = []
    for f in range(n_splits):
        val_idx = np.where(run_folds == f)[0]
        tr_idx = np.where(run_folds != f)[0]
        folds.append((tr_idx, val_idx))
    return folds


class StandardScalerNP:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# 2. Conventional Non-AI Baseline (Threshold + Residual Detector)
# ---------------------------------------------------------------------------
class ThresholdBaseline:
    """
    Conventional non-AI protection/monitoring logic:
      - Open-Switch: vout_mean < 9.0 V or iL_mean < 0.25 A
      - Sensor Fault: |d - Vref/Vin| > tau_d
      - Cap Degradation: vout_pp > tau_vpp (classic time-domain ripple monitor)
      - Normal: otherwise
    Thresholds tau_d and tau_vpp are tuned strictly on training CV folds.
    """
    def __init__(self, tau_d=0.045, tau_vpp=0.18):
        self.tau_d = tau_d
        self.tau_vpp = tau_vpp

    def predict(self, df):
        preds = np.zeros(len(df), dtype=int)
        v_mean = df["vout_mean"].to_numpy()
        i_mean = df["iL_mean"].to_numpy()
        d_res = df["abs_duty_residual"].to_numpy()
        v_pp = df["vout_pp"].to_numpy()

        is_open = (v_mean < 9.0) | (i_mean < 0.25)
        is_sens = (~is_open) & (d_res > self.tau_d)
        is_cap = (~is_open) & (~is_sens) & (v_pp > self.tau_vpp)

        preds[is_open] = 1
        preds[is_sens] = 3
        preds[is_cap] = 2
        return preds


# ---------------------------------------------------------------------------
# 3. Random Forest Classifier (CART Trees with Gini Impurity)
# ---------------------------------------------------------------------------
class DecisionTreeCART:
    def __init__(self, max_depth=8, min_samples_leaf=2, max_features=5, n_classes=4):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_classes = n_classes
        self.feature_importances_ = None

    def _gini(self, counts, total):
        if total == 0:
            return 0.0
        p = counts / total
        return 1.0 - np.sum(p * p)

    def _build(self, X, y, depth, rng):
        n_samples, n_feats = X.shape
        counts = np.bincount(y, minlength=self.n_classes)
        pred = int(np.argmax(counts))
        gini_parent = self._gini(counts, n_samples)

        if depth >= self.max_depth or n_samples < 2 * self.min_samples_leaf or gini_parent == 0.0:
            return ("leaf", pred)

        feat_indices = rng.choice(n_feats, size=min(self.max_features, n_feats), replace=False)
        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0

        for f in feat_indices:
            vals = X[:, f]
            order = np.argsort(vals)
            sv = vals[order]
            sy = y[order]

            # Evaluate candidate split points using vectorized cumulative class counts
            diff_mask = sv[1:] > sv[:-1]
            if not np.any(diff_mask):
                continue

            one_hot = np.zeros((n_samples, self.n_classes), dtype=np.float64)
            one_hot[np.arange(n_samples), sy] = 1.0
            left_counts = np.cumsum(one_hot, axis=0)[:-1]
            right_counts = counts - left_counts
            left_n = np.arange(1, n_samples)
            right_n = n_samples - left_n

            valid = diff_mask & (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            lc = left_counts[valid]
            rc = right_counts[valid]
            ln = left_n[valid][:, None]
            rn = right_n[valid][:, None]

            g_left = 1.0 - np.sum((lc / ln) ** 2, axis=1)
            g_right = 1.0 - np.sum((rc / rn) ** 2, axis=1)
            weighted_g = (ln[:, 0] * g_left + rn[:, 0] * g_right) / n_samples
            gains = gini_parent - weighted_g
            idx_max = int(np.argmax(gains))
            if gains[idx_max] > best_gain:
                best_gain = float(gains[idx_max])
                best_feat = int(f)
                split_pos = np.where(valid)[0][idx_max]
                best_thr = 0.5 * (sv[split_pos] + sv[split_pos + 1])

        if best_feat == -1 or best_gain <= 1e-9:
            return ("leaf", pred)

        self.feature_importances_[best_feat] += best_gain * n_samples
        left_mask = X[:, best_feat] <= best_thr
        left_node = self._build(X[left_mask], y[left_mask], depth + 1, rng)
        right_node = self._build(X[~left_mask], y[~left_mask], depth + 1, rng)
        return ("node", best_feat, best_thr, left_node, right_node)

    def fit(self, X, y, rng):
        self.feature_importances_ = np.zeros(X.shape[1], dtype=np.float64)
        self.tree_ = self._build(X, y, 0, rng)
        s = self.feature_importances_.sum()
        if s > 0:
            self.feature_importances_ /= s
        return self

    def _predict_one(self, x, node):
        while node[0] != "leaf":
            _, f, thr, left, right = node
            node = left if x[f] <= thr else right
        return node[1]

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree_) for x in X], dtype=int)


class RandomForestNP:
    def __init__(self, n_estimators=60, max_depth=8, min_samples_leaf=2, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n_samples, n_feats = X.shape
        max_features = max(2, int(np.sqrt(n_feats)))
        self.trees_ = []
        imp = np.zeros(n_feats, dtype=np.float64)
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n_samples, size=n_samples)
            t = DecisionTreeCART(self.max_depth, self.min_samples_leaf, max_features, n_classes=4)
            t.fit(X[idx], y[idx], rng)
            self.trees_.append(t)
            imp += t.feature_importances_
        self.feature_importances_ = imp / self.n_estimators
        return self

    def predict(self, X):
        votes = np.zeros((len(X), 4), dtype=int)
        for t in self.trees_:
            preds = t.predict(X)
            votes[np.arange(len(X)), preds] += 1
        return np.argmax(votes, axis=1)


# ---------------------------------------------------------------------------
# 4. RBF-Kernel Multi-Class SVM (L2-Hinge OvR in Primal/Kernel Representer)
# ---------------------------------------------------------------------------
class RBFKernelSVM:
    def __init__(self, C=10.0, gamma=0.05):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        self.X_train_ = X.copy()
        n = len(X)
        sq_dists = cdist(X, X, "sqeuclidean")
        K = np.exp(-self.gamma * sq_dists)
        self.alphas_ = np.zeros((4, n))
        self.biases_ = np.zeros(4)

        for c in range(4):
            yc = np.where(y == c, 1.0, -1.0)

            def obj_and_grad(params):
                a = params[:-1]
                b = params[-1]
                Ka = K @ a
                scores = Ka + b
                margin = 1.0 - yc * scores
                active = margin > 0.0
                loss = 0.5 * (a @ Ka) + 0.5 * self.C * np.sum(margin[active] ** 2)
                # Gradient w.r.t. a and b
                d_scores = np.where(active, -self.C * margin * yc, 0.0)
                grad_a = Ka + K @ d_scores
                grad_b = np.sum(d_scores)
                return loss, np.append(grad_a, grad_b)

            res = minimize(obj_and_grad, np.zeros(n + 1), jac=True, method="L-BFGS-B",
                           options={"maxiter": 120})
            self.alphas_[c] = res.x[:-1]
            self.biases_[c] = res.x[-1]
        return self

    def predict(self, X):
        sq_dists = cdist(X, self.X_train_, "sqeuclidean")
        K_test = np.exp(-self.gamma * sq_dists)
        scores = K_test @ self.alphas_.T + self.biases_[None, :]
        return np.argmax(scores, axis=1)


# ---------------------------------------------------------------------------
# 5. Multi-Layer Perceptron (1-Hidden-Layer ReLU + Softmax via L-BFGS-B)
# ---------------------------------------------------------------------------
class MLPClassifierNP:
    def __init__(self, hidden=24, alpha=1e-2, seed=42):
        self.hidden = hidden
        self.alpha = alpha
        self.seed = seed

    def _unpack(self, theta, d_in, h, k):
        i1 = d_in * h
        i2 = i1 + h
        i3 = i2 + h * k
        W1 = theta[:i1].reshape(d_in, h)
        b1 = theta[i1:i2]
        W2 = theta[i2:i3].reshape(h, k)
        b2 = theta[i3:]
        return W1, b1, W2, b2

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d_in = X.shape
        h, k = self.hidden, 4
        Y_oh = np.zeros((n, k))
        Y_oh[np.arange(n), y] = 1.0

        W1 = rng.normal(0, np.sqrt(2.0 / d_in), size=(d_in, h))
        b1 = np.zeros(h)
        W2 = rng.normal(0, np.sqrt(2.0 / h), size=(h, k))
        b2 = np.zeros(k)
        theta0 = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])

        def obj_and_grad(theta):
            W1, b1, W2, b2 = self._unpack(theta, d_in, h, k)
            Z1 = X @ W1 + b1
            A1 = np.maximum(0.0, Z1)
            Z2 = A1 @ W2 + b2
            Z2 -= Z2.max(axis=1, keepdims=True)
            expZ = np.exp(Z2)
            P = expZ / expZ.sum(axis=1, keepdims=True)

            loss = -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0)))
            loss += 0.5 * self.alpha * (np.sum(W1 * W1) + np.sum(W2 * W2))

            dZ2 = (P - Y_oh) / n
            dW2 = A1.T @ dZ2 + self.alpha * W2
            db2 = dZ2.sum(axis=0)
            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * (Z1 > 0.0)
            dW1 = X.T @ dZ1 + self.alpha * W1
            db1 = dZ1.sum(axis=0)
            return loss, np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])

        res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.params_ = self._unpack(res.x, d_in, h, k)
        return self

    def predict(self, X):
        W1, b1, W2, b2 = self.params_
        A1 = np.maximum(0.0, X @ W1 + b1)
        Z2 = A1 @ W2 + b2
        return np.argmax(Z2, axis=1)


# ---------------------------------------------------------------------------
# 6. Metrics & False-Alarm Audit
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred, is_trans_win):
    cm = np.zeros((4, 4), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1

    per_class = {}
    f1s = []
    for c in range(4):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[CLASS_NAMES[c]] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(cm[c, :].sum()),
        }

    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(np.mean(f1s))

    # False-Alarm Rate (FAR) on all Normal windows & specifically on Normal Transient windows
    norm_mask = (y_true == 0)
    far_all_normal = float(np.mean(y_pred[norm_mask] != 0))
    trans_mask = (y_true == 0) & (is_trans_win == 1)
    steady_mask = (y_true == 0) & (is_trans_win == 0)
    far_transient = float(np.mean(y_pred[trans_mask] != 0)) if np.any(trans_mask) else 0.0
    far_steady = float(np.mean(y_pred[steady_mask] != 0)) if np.any(steady_mask) else 0.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "far_all_normal": round(far_all_normal, 4),
        "far_steady_normal": round(far_steady, 4),
        "far_transient_normal": round(far_transient, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def macro_f1_score(y_true, y_pred):
    f1s = []
    for c in range(4):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return float(np.mean(f1s))


# ---------------------------------------------------------------------------
# 7. Publication-Grade Plots (220 DPI)
# ---------------------------------------------------------------------------
def make_plots(base_dir, df, meta, results, rf_importances):
    fig_dir = os.path.join(base_dir, "results", "figures")
    raw_dir = os.path.join(base_dir, "data", "raw")
    os.makedirs(fig_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })

    # --- Figure 1: Representative Fault Waveforms (4 panels) ---
    sample_runs = [
        (meta[meta["subtype"] == "load_step"].iloc[0]["run_id"], "Class 0: Normal (Load Step at 36 ms)", "#1e3a5f"),
        (meta[meta["label"] == 1].iloc[0]["run_id"], "Class 1: Open-Switch Fault (at 36 ms)", "#b91c1c"),
        (meta[meta["label"] == 2].iloc[0]["run_id"], "Class 2: Capacitor Degradation (C drop + ESR rise)", "#d97706"),
        (meta[meta["label"] == 3].iloc[0]["run_id"], "Class 3: Voltage Sensor Fault (Offset/Gain Drift)", "#0f766e"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True)
    for ax, (rid, title, col) in zip(axes.flat, sample_runs):
        rdf = pd.read_csv(os.path.join(raw_dir, f"run_{int(rid):03d}.csv"))
        t_ms = rdf["time_s"].to_numpy() * 1e3
        ax.plot(t_ms, rdf["vout_m"], color=col, lw=1.1, label="v_out (V)")
        ax2 = ax.twinx()
        ax2.plot(t_ms, rdf["iL_m"], color="#64748b", lw=0.9, alpha=0.85, linestyle="--", label="i_L (A)")
        ax.axvline(36.0, color="#94a3b8", lw=0.8, linestyle=":")
        ax.set_title(title, fontweight="bold", fontsize=7.5)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("v_out,m (V)", color=col)
        ax2.set_ylabel("i_L,m (A)", color="#475569")
        ax.grid(True, alpha=0.25)
    fig.savefig(os.path.join(fig_dir, "fig1_fault_waveforms.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Physics Signatures (20 kHz Ripple vs Duty Residual) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True)
    colors = ["#1e3a5f", "#b91c1c", "#d97706", "#0f766e"]
    data_v20 = [df[df["label"] == c]["vout_fft_20k"].to_numpy() * 1e3 for c in range(4)]
    bp1 = ax1.boxplot(data_v20, tick_labels=CLASS_NAMES, patch_artist=True, showfliers=False)
    for patch, c in zip(bp1["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax1.set_title("20 kHz Output Voltage Ripple (FFT)", fontweight="bold")
    ax1.set_ylabel("20 kHz Amplitude (mV)")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.3)

    data_dr = [df[df["label"] == c]["abs_duty_residual"].to_numpy() for c in range(4)]
    bp2 = ax2.boxplot(data_dr, tick_labels=CLASS_NAMES, patch_artist=True, showfliers=False)
    for patch, c in zip(bp2["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_title("Physics Residual |d - V_ref / V_in|", fontweight="bold")
    ax2.set_ylabel("Absolute Duty Residual")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "fig2_physics_signatures.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: 2x2 Confusion Matrices (Test Set, 351 Windows) ---
    model_keys = ["Conventional Baseline", "Random Forest", "RBF-SVM", "MLP Neural Net"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), constrained_layout=True)
    for ax, mname in zip(axes.flat, model_keys):
        cm = np.array(results[mname]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(90, cm.max()))
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["Norm", "Open", "Cap", "Sens"], fontsize=8.5)
        ax.set_yticklabels(["Norm", "Open", "Cap", "Sens"], fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{mname} (F1={results[mname]['macro_f1']:.3f})", fontweight="bold", fontsize=9.5)
        for i in range(4):
            for j in range(4):
                val = cm[i, j]
                txt_col = "white" if val > cm.max() * 0.55 else "#1f2937"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9)
    fig.savefig(os.path.join(fig_dir, "fig3_confusion_matrices.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Model Comparison & Top-10 Feature Importances ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    x = np.arange(len(model_keys))
    w = 0.25
    accs = [results[m]["accuracy"] * 100 for m in model_keys]
    f1s = [results[m]["macro_f1"] * 100 for m in model_keys]
    fars = [results[m]["far_transient_normal"] * 100 for m in model_keys]

    ax1.bar(x - w, accs, w, label="Accuracy (%)", color="#1e3a5f")
    ax1.bar(x, f1s, w, label="Macro-F1 (%)", color="#0f766e")
    ax1.bar(x + w, fars, w, label="Transient FAR (%)", color="#d97706")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Baseline", "RF", "RBF-SVM", "MLP"], fontsize=9)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Baseline vs. ML Models (Test Set)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    top_idx = np.argsort(rf_importances)[-10:]
    ax2.barh([FEATURE_COLS[i] for i in top_idx], rf_importances[top_idx], color="#1e3a5f", alpha=0.85)
    ax2.set_title("Top-10 Random Forest Features", fontweight="bold")
    ax2.set_xlabel("Mean Gini Importance")
    ax2.grid(axis="x", alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "fig4_comparison_and_importance.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_csv(os.path.join(base_dir, "data", "features.csv"))
    meta = pd.read_csv(os.path.join(base_dir, "data", "run_metadata.csv"))

    # Leak-free 75/25 run-level split
    train_mask, test_mask = stratified_run_split(df, test_frac=0.25, seed=42)
    df_train = df[train_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)

    assert len(set(df_train["run_id"]).intersection(set(df_test["run_id"]))) == 0, "Data leakage detected!"

    X_train_raw = df_train[FEATURE_COLS].to_numpy()
    y_train = df_train["label"].to_numpy()
    X_test_raw = df_test[FEATURE_COLS].to_numpy()
    y_test = df_test["label"].to_numpy()
    is_trans_test = df_test["is_transient_window"].to_numpy()

    folds = stratified_group_kfold(df_train, n_splits=4, seed=42)
    results = {}

    # 1. Tune & Evaluate Conventional Non-AI Baseline
    best_b_score, best_b_params = -1.0, (0.045, 0.18)
    for tau_d in [0.035, 0.045, 0.055]:
        for tau_vpp in [0.15, 0.22, 0.30, 0.45]:
            fold_scores = []
            for _, va in folds:
                p = ThresholdBaseline(tau_d, tau_vpp).predict(df_train.iloc[va])
                fold_scores.append(macro_f1_score(y_train[va], p))
            sc = float(np.mean(fold_scores))
            if sc > best_b_score:
                best_b_score, best_b_params = sc, (tau_d, tau_vpp)
    b_model = ThresholdBaseline(*best_b_params)
    results["Conventional Baseline"] = evaluate_predictions(y_test, b_model.predict(df_test), is_trans_test)
    results["Conventional Baseline"]["best_params"] = {"tau_d": best_b_params[0], "tau_vpp": best_b_params[1]}
    results["Conventional Baseline"]["cv_macro_f1"] = round(best_b_score, 4)

    # 2. Tune & Evaluate Random Forest
    best_rf_score, best_rf_params = -1.0, (8, 2)
    for md in [4, 6, 10]:
        for msl in [2, 5]:
            fold_scores = []
            for tr, va in folds:
                rf = RandomForestNP(n_estimators=40, max_depth=md, min_samples_leaf=msl, seed=42)
                rf.fit(X_train_raw[tr], y_train[tr])
                fold_scores.append(macro_f1_score(y_train[va], rf.predict(X_train_raw[va])))
            sc = float(np.mean(fold_scores))
            if sc > best_rf_score:
                best_rf_score, best_rf_params = sc, (md, msl)
    rf_final = RandomForestNP(n_estimators=60, max_depth=best_rf_params[0],
                              min_samples_leaf=best_rf_params[1], seed=42)
    rf_final.fit(X_train_raw, y_train)
    results["Random Forest"] = evaluate_predictions(y_test, rf_final.predict(X_test_raw), is_trans_test)
    results["Random Forest"]["best_params"] = {"n_estimators": 60, "max_depth": best_rf_params[0],
                                               "min_samples_leaf": best_rf_params[1]}
    results["Random Forest"]["cv_macro_f1"] = round(best_rf_score, 4)

    # 3. Tune & Evaluate RBF-Kernel SVM (with leak-free StandardScaler inside each fold)
    best_svm_score, best_svm_params = -1.0, (10.0, 0.05)
    for C in [1.0, 10.0, 50.0]:
        for gamma in [0.02, 0.05, 0.1]:
            fold_scores = []
            for tr, va in folds:
                sc_fold = StandardScalerNP()
                Xtr = sc_fold.fit_transform(X_train_raw[tr])
                Xva = sc_fold.transform(X_train_raw[va])
                svm = RBFKernelSVM(C=C, gamma=gamma).fit(Xtr, y_train[tr])
                fold_scores.append(macro_f1_score(y_train[va], svm.predict(Xva)))
            sc = float(np.mean(fold_scores))
            if sc > best_svm_score:
                best_svm_score, best_svm_params = sc, (C, gamma)
    scaler_full = StandardScalerNP()
    X_train_sc = scaler_full.fit_transform(X_train_raw)
    X_test_sc = scaler_full.transform(X_test_raw)
    svm_final = RBFKernelSVM(C=best_svm_params[0], gamma=best_svm_params[1]).fit(X_train_sc, y_train)
    results["RBF-SVM"] = evaluate_predictions(y_test, svm_final.predict(X_test_sc), is_trans_test)
    results["RBF-SVM"]["best_params"] = {"C": best_svm_params[0], "gamma": best_svm_params[1]}
    results["RBF-SVM"]["cv_macro_f1"] = round(best_svm_score, 4)

    # 4. Tune & Evaluate MLP Neural Network
    best_mlp_score, best_mlp_params = -1.0, (24, 1e-2)
    for hidden in [16, 32]:
        for alpha in [1e-3, 1e-2]:
            fold_scores = []
            for tr, va in folds:
                sc_fold = StandardScalerNP()
                Xtr = sc_fold.fit_transform(X_train_raw[tr])
                Xva = sc_fold.transform(X_train_raw[va])
                mlp = MLPClassifierNP(hidden=hidden, alpha=alpha, seed=42).fit(Xtr, y_train[tr])
                fold_scores.append(macro_f1_score(y_train[va], mlp.predict(Xva)))
            sc = float(np.mean(fold_scores))
            if sc > best_mlp_score:
                best_mlp_score, best_mlp_params = sc, (hidden, alpha)
    mlp_final = MLPClassifierNP(hidden=best_mlp_params[0], alpha=best_mlp_params[1], seed=42).fit(X_train_sc, y_train)
    results["MLP Neural Net"] = evaluate_predictions(y_test, mlp_final.predict(X_test_sc), is_trans_test)
    results["MLP Neural Net"]["best_params"] = {"hidden_units": best_mlp_params[0], "alpha": best_mlp_params[1]}
    results["MLP Neural Net"]["cv_macro_f1"] = round(best_mlp_score, 4)

    # Save JSON summary & Markdown results table
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    payload = {
        "split_info": {
            "train_runs": int(df_train["run_id"].nunique()),
            "test_runs": int(df_test["run_id"].nunique()),
            "train_windows": int(len(df_train)),
            "test_windows": int(len(df_test)),
            "test_normal_windows": int(np.sum(y_test == 0)),
            "test_transient_windows": int(np.sum((y_test == 0) & (is_trans_test == 1))),
        },
        "models": results,
        "top_features": [
            {"feature": FEATURE_COLS[i], "importance": round(float(rf_final.feature_importances_[i]), 4)}
            for i in np.argsort(rf_final.feature_importances_)[::-1][:10]
        ],
    }
    with open(os.path.join(res_dir, "metrics_summary.json"), "w") as f:
        json.dump(payload, f, indent=2)

    make_plots(base_dir, df, meta, results, rf_final.feature_importances_)

    print("=== REAL TEST-SET EVALUATION SUMMARY (351 windows from 39 unseen runs) ===")
    for m, r in results.items():
        print(f"{m:22s} | CV-F1: {r['cv_macro_f1']:.4f} | Test Acc: {r['accuracy']:.4f} | "
              f"Macro-F1: {r['macro_f1']:.4f} | FAR(all): {r['far_all_normal']:.4f} | "
              f"FAR(trans): {r['far_transient_normal']:.4f}")
    print("\nTop 5 RF features:", payload["top_features"][:5])


if __name__ == "__main__":
    main()
