"""
train_classifier.py
Trains a Random Forest to classify bearing condition from the extracted
features, evaluates accuracy, and shows a confusion matrix + feature
importance -- so we can see exactly what the model is learning and where
it gets confused.
"""

import pandas as pd
import numpy as np
import sys
import joblib
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

def train_and_evaluate(data_dir):
    df = pd.read_csv(f"{data_dir}/features.csv")
    X = df.drop(columns=["label", "source_file"], errors="ignore")
    y = df["label"].values
    groups = df["source_file"].values

    logo = LeaveOneGroupOut()
    all_true, all_pred, fold_accs = [], [], []

    print(f"Leave-One-File-Out CV: {logo.get_n_splits(groups=groups)} folds "
          f"(each fold trains on 11 files, tests on the 1 held out)\n")

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        test_file = groups[test_idx][0]

        clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=8)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        fold_accs.append(acc)
        all_true.extend(y_test)
        all_pred.extend(y_pred)
        print(f"  Fold {fold_i+1:2d} | held out: {test_file:20s} | true={y_test[0]:11s} | acc={acc*100:5.1f}%")

    overall_acc = accuracy_score(all_true, all_pred)
    print(f"\nMean per-fold accuracy: {np.mean(fold_accs)*100:.1f}% (+/- {np.std(fold_accs)*100:.1f}%)")
    print(f"Overall pooled accuracy: {overall_acc*100:.1f}%\n")
    print("Pooled classification report (all folds combined):")
    print(classification_report(all_true, all_pred))

    # Confusion matrix (pooled across all folds)
    labels = sorted(set(y))
    cm = confusion_matrix(all_true, all_pred, labels=labels)

    # Train final model on ALL data for deployment/saving
    final_clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=8)
    final_clf.fit(X, y)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — Leave-One-File-Out CV (Pooled Acc: {overall_acc*100:.1f}%)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.colorbar(im, ax=ax)

    # Feature importance from the final model (trained on all data)
    ax2 = axes[1]
    importances = pd.Series(final_clf.feature_importances_, index=X.columns).sort_values()
    importances.plot(kind="barh", ax=ax2, color="#2563eb")
    ax2.set_title("Feature Importance (final model)")
    ax2.set_xlabel("Importance")

    plt.tight_layout()
    out_path = f"{data_dir}/classifier_results.png"
    plt.savefig(out_path, dpi=130)
    print(f"\nSaved {out_path}")

    joblib.dump(final_clf, f"{data_dir}/model.joblib")
    print(f"Saved final model (trained on all {len(X)} samples) to {data_dir}/model.joblib")

    return final_clf, overall_acc

if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data_real"
    train_and_evaluate(data_dir)
