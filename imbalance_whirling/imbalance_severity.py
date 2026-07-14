"""
imbalance_severity.py
============================================================
MODULE: Whirling Shaft / Rotor Imbalance Severity
============================================================
Real problem: rotating shafts (turbines, pumps, motors) whirl when mass is
unevenly distributed around the rotation axis. Small imbalance is normal;
large imbalance risks bearing wear and catastrophic failure. This module
simulates the classic ROTATING UNBALANCE response and trains a model to
estimate imbalance severity from vibration alone.

Physics: rotating unbalance forced vibration (Den Hartog / Rao standard
result). For a rotor with unbalance mass m0 at eccentricity e, rotating at
speed w, the steady-state vibration amplitude of the (much larger) supporting
mass M is:
    X = (m0*e/M) * r^2 / sqrt((1-r^2)^2 + (2*zeta*r)^2)
where r = w/wn is the frequency ratio. Unlike simple forced vibration, this
response is driven by the ROTATION SPEED ITSELF (the "excitation" comes from
the imbalance, not an external source), so X grows with w^2 at low speed and
saturates near 1.0 (in units of m0*e/M) at high speed -- the classic
unbalance response curve.
"""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

FS = 2000
DURATION = 1.0

def unbalance_response(t, M, wn, zeta, m0e, w_rotate):
    """m0e = unbalance mass-eccentricity product (kg*m) -- this IS the
    severity we want to estimate. w_rotate = shaft rotation speed (rad/s)."""
    r = w_rotate / wn
    X = (m0e / M) * r**2 / np.sqrt((1 - r**2)**2 + (2*zeta*r)**2)
    phase = np.arctan2(2*zeta*r, 1 - r**2)
    x = X * np.sin(w_rotate * t - phase)
    return x, r

def severity_label(m0e_grams_mm):
    """ISO 21940-style coarse banding (illustrative, not the literal
    standard) based on unbalance magnitude."""
    if m0e_grams_mm < 15:
        return "acceptable"
    elif m0e_grams_mm < 40:
        return "moderate"
    else:
        return "severe"

def simulate_dataset(n_samples=900, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    rows = []

    for i in range(n_samples):
        M = rng.uniform(20, 60)           # kg, rotor+housing mass
        wn = 2*np.pi*rng.uniform(40, 90)  # rad/s, natural freq of mount
        zeta = rng.uniform(0.03, 0.1)
        rpm = rng.uniform(600, 3600)
        w_rotate = rpm * 2*np.pi / 60

        m0e_gmm = rng.uniform(2, 60)      # unbalance severity, g*mm
        m0e = m0e_gmm * 1e-6              # convert to kg*m

        x, r = unbalance_response(t, M, wn, zeta, m0e, w_rotate)
        x += rng.normal(0, 0.01*np.max(np.abs(x))+1e-8, size=len(t))

        rows.append({
            "rms": np.sqrt(np.mean(x**2)),
            "peak": np.max(np.abs(x)),
            "crest_factor": np.max(np.abs(x)) / (np.sqrt(np.mean(x**2))+1e-9),
            "kurtosis": kurtosis(x),
            "rpm": rpm,
            "rotor_mass_kg": M,       # known design spec, unlike wn/zeta
            "freq_ratio": r,
            "m0e_gmm": m0e_gmm,
            "label": severity_label(m0e_gmm),
        })
    return pd.DataFrame(rows)

def build_and_evaluate():
    df = simulate_dataset()
    print(f"Simulated {len(df)} rotor samples")
    print(df["label"].value_counts().to_string())

    feature_cols = ["rms", "peak", "crest_factor", "kurtosis", "rpm", "rotor_mass_kg"]
    X = df[feature_cols]

    # Regression: estimate the actual unbalance magnitude (g*mm) from vibration
    y_reg = df["m0e_gmm"]
    Xtr, Xte, ytr, yte = train_test_split(X, y_reg, test_size=0.3, random_state=42)
    reg = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)
    r2 = r2_score(yte, pred)
    mae = mean_absolute_error(yte, pred)
    print(f"\nUnbalance magnitude regression: R^2={r2:.3f}, MAE={mae:.2f} g*mm")

    # Classification: severity band, more actionable for an alert system
    y_clf = df["label"]
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y_clf, test_size=0.3, random_state=42, stratify=y_clf)
    clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    clf.fit(Xtr2, ytr2)
    pred_clf = clf.predict(Xte2)
    acc = accuracy_score(yte2, pred_clf)
    print(f"\nSeverity classification accuracy: {acc*100:.1f}%")
    print(classification_report(yte2, pred_clf))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.scatter(yte, pred, s=12, alpha=0.5, color="#5b9dd9")
    lims = [0, max(yte.max(), pred.max())]
    ax.plot(lims, lims, "k--", alpha=0.4, label="perfect prediction")
    ax.set_xlabel("True unbalance magnitude (g·mm)")
    ax.set_ylabel("Predicted unbalance magnitude (g·mm)")
    ax.set_title(f"Unbalance regression (R²={r2:.2f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    labels_order = ["acceptable", "moderate", "severe"]
    cm = confusion_matrix(yte2, pred_clf, labels=labels_order)
    ax2 = axes[1]
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(3)); ax2.set_yticks(range(3))
    ax2.set_xticklabels(labels_order); ax2.set_yticklabels(labels_order)
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title(f"Severity Band Classification (Acc: {acc*100:.1f}%)")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, cm[i,j], ha="center", va="center",
                      color="white" if cm[i,j] > cm.max()/2 else "black")
    plt.colorbar(im, ax=ax2)

    plt.tight_layout()
    plt.savefig("results/imbalance_severity_results.png", dpi=130)
    print("Saved results/imbalance_severity_results.png")
    return reg, clf

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    build_and_evaluate()
