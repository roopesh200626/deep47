"""
MODULE 3: Parkinson's Disease Classification using SVM
======================================================
Loads features.csv (produced by Module 2) and:

  1. Splits data → train (80%) / test (20%)
  2. Scales features with StandardScaler
  3. Trains an RBF-kernel SVM
  4. Evaluates: accuracy, confusion matrix, classification report
  5. Predicts a single sample (from real recording or synthetic)
  6. Plots: confusion matrix heatmap + decision-boundary PCA projection

Run after Module 2 so features.csv exists.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend → saves PNG files
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.decomposition import PCA

# ── Config ────────────────────────────────────────────────────────────────────
FEATURES_CSV = os.path.join("data", "features.csv")
RAW_CSV      = os.path.join("data", "raw_data.csv")
OUTPUT_DIR   = "data"

FEATURE_COLS = [
    "mean_x", "mean_y",
    "std_x", "std_y",
    "amplitude_x", "amplitude_y",
    "mean_velocity", "rms_velocity", "mean_acceleration",
    "dominant_freq_x", "dominant_freq_y",
    "spectral_entropy_x", "power_ratio_tremor_x",
]
LABEL_COL    = "label"
LABEL_NAMES  = ["Normal", "Parkinson's Risk"]
RANDOM_STATE = 42


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Load features and labels from CSV."""
    if not os.path.exists(FEATURES_CSV):
        sys.exit(f"[ERROR] {FEATURES_CSV} not found. Run module2_feature_extraction.py first.")
    df = pd.read_csv(FEATURES_CSV)
    missing = [c for c in FEATURE_COLS + [LABEL_COL] if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Missing columns in CSV: {missing}")
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy(dtype=int)
    return X, y


def plot_confusion_matrix(cm: np.ndarray, save_path: str):
    """Save a styled confusion-matrix PNG."""
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    im = ax.imshow(cm, interpolation="nearest",
                   cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(LABEL_NAMES)),
        yticks=np.arange(len(LABEL_NAMES)),
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    ax.title.set_color("white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.tick_params(colors="white")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] < thresh else "black",
                    fontsize=14, fontweight="bold")

    fig.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[OK] Confusion matrix saved → {save_path}")


def plot_pca_boundary(X_train_s: np.ndarray, y_train: np.ndarray,
                       X_test_s: np.ndarray,  y_test: np.ndarray,
                       clf: SVC, save_path: str):
    """Project to 2-D PCA space and visualise decision boundary."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_train_2d = pca.fit_transform(X_train_s)
    X_test_2d  = pca.transform(X_test_s)

    # Mesh
    x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
    y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))

    # Retrain a fast SVM directly on 2-D PCA for visualisation only
    clf_2d = SVC(kernel="rbf", C=1.0, gamma="scale",
                 probability=True, random_state=RANDOM_STATE)
    clf_2d.fit(X_train_2d, y_train)
    Z = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    ax.contourf(xx, yy, Z, alpha=0.25,
                colors=["#00bcd4", "#ff4081"])
    ax.contour(xx, yy, Z, linewidths=1.5, colors="white", alpha=0.4)

    colors = ["#00e5ff", "#ff4081"]
    markers = ["o", "^"]
    for cls, col, mk, lbl in zip([0, 1], colors, markers, LABEL_NAMES):
        mask = y_test == cls
        ax.scatter(X_test_2d[mask, 0], X_test_2d[mask, 1],
                   c=col, marker=mk, s=60, edgecolors="white",
                   linewidths=0.5, label=f"Test – {lbl}", zorder=3)

    legend_patches = [
        mpatches.Patch(color=colors[i], label=LABEL_NAMES[i]) for i in range(2)
    ]
    ax.legend(handles=legend_patches, facecolor="#1a1a2e", labelcolor="white",
              fontsize=9, loc="upper right")
    ax.set_xlabel("PCA Component 1", color="white")
    ax.set_ylabel("PCA Component 2", color="white")
    ax.set_title("SVM Decision Boundary (PCA 2-D Projection)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    fig.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[OK] PCA decision boundary saved → {save_path}")


def predict_single(scaler: StandardScaler, clf: SVC,
                   sample_features: dict) -> str:
    """Predict one sample and return human-readable result."""
    x_vec = np.array([[sample_features[c] for c in FEATURE_COLS]])
    x_scaled = scaler.transform(x_vec)
    pred  = clf.predict(x_scaled)[0]
    proba = clf.predict_proba(x_scaled)[0]
    label = LABEL_NAMES[pred]
    conf  = proba[pred] * 100
    return f"{label}  (confidence: {conf:.1f}%)"


# ── Main ──────────────────────────────────────────────────────────────────────

def run_classification():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Parkinson's SVM Classifier")
    print("=" * 60)

    # 1 – Load
    X, y = load_data()
    print(f"\n[INFO] Dataset: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"       Normal: {(y==0).sum()}  |  Parkinson's Risk: {(y==1).sum()}")

    # 2 – Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3 – Scale
    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 4 – Train SVM
    clf = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train_s, y_train)
    print("\n[INFO] SVM trained (kernel=rbf, C=1.0)")

    # 5 – Cross-validation
    cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5)
    print(f"[INFO] 5-Fold CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # 6 – Evaluate on test set
    y_pred = clf.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)

    print("\n── Test Set Results ─────────────────────────────────────────────")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))
    print("  Confusion Matrix:")
    print(cm)

    # 7 – Save plots
    plot_confusion_matrix(cm, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_pca_boundary(X_train_s, y_train, X_test_s, y_test, clf,
                      os.path.join(OUTPUT_DIR, "pca_boundary.png"))

    # 8 – Predict on real recording if available
    print("\n── Single-Sample Prediction ──────────────────────────────────────")
    if os.path.exists(RAW_CSV):
        # Import here to avoid circular dependency
        sys.path.insert(0, os.path.dirname(__file__))
        from module2_feature_extraction import extract_features
        df_raw = pd.read_csv(RAW_CSV)
        if not df_raw.empty:
            feats = extract_features(df_raw)
            result = predict_single(scaler, clf, feats)
            print(f"  Real recording result : {result}")
        else:
            print("[WARN] raw_data.csv is empty.")
    else:
        # Demo with synthetic "Parkinson's-like" sample
        rng  = np.random.default_rng(7)
        demo = {c: float(rng.uniform(0, 1)) for c in FEATURE_COLS}
        demo["dominant_freq_x"]      = 5.0   # 5 Hz → Parkinson band
        demo["power_ratio_tremor_x"] = 0.75
        demo["std_x"]                = 0.08
        result = predict_single(scaler, clf, demo)
        print(f"  Demo (synthetic Parkinson sample) : {result}")

    print("\n[DONE] Module 3 complete.\n")


if __name__ == "__main__":
    run_classification()
