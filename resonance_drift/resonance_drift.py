"""
resonance_drift.py
============================================================
MODULE: Resonance Drift Detection
============================================================
Real problem: a machine's natural frequency (wn = sqrt(k/m)) isn't fixed --
it shifts over time as bearings wear, mounts loosen, or temperature changes
stiffness. If the operating (excitation) frequency drifts close to the
CURRENT natural frequency, resonance risk grows even if nothing has changed
about how the machine is driven. This module simulates that scenario and
trains a classifier to flag rising resonance risk from vibration alone,
without needing to know wn in advance.

Physics: SDOF forced vibration response,
    x(t) amplitude ~ F0 / sqrt((k - m*w^2)^2 + (c*w)^2)
Amplitude and phase both change characteristically as excitation frequency
w approaches natural frequency wn = sqrt(k/m). We simulate m, c, k drifting
slowly (representing wear/thermal effects) across many synthetic "machines"
and label each sample by how close it is to resonance (safe / caution /
critical), based on the frequency ratio r = w/wn.
"""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

FS = 2000  # Hz, sampling rate for simulated accelerometer
DURATION = 1.0

def sdof_forced_response(t, m, c, k, F0, w_excite):
    """Steady-state forced response of an SDOF system (classic result from
    m*x'' + c*x' + k*x = F0*sin(w*t)):
        X = F0 / sqrt((k - m*w^2)^2 + (c*w)^2)
        phase = atan2(c*w, k - m*w^2)
    """
    wn = np.sqrt(k / m)
    zeta = c / (2 * np.sqrt(k * m))
    denom = np.sqrt((k - m * w_excite**2)**2 + (c * w_excite)**2)
    X = F0 / denom
    phase = np.arctan2(c * w_excite, k - m * w_excite**2)
    x = X * np.sin(w_excite * t - phase)
    return x, wn, zeta

def risk_label(r):
    """r = frequency ratio (excitation / natural). Classic vibration
    isolation/resonance risk bands."""
    if r < 0.75 or r > 1.4:
        return "safe"
    elif r < 0.9 or r > 1.15:
        return "caution"
    else:
        return "critical"

def simulate_dataset(n_samples=900, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    rows = []
    signals = []

    for i in range(n_samples):
        # Base machine parameters, varied per "machine"
        m = rng.uniform(8, 15)          # kg
        k = rng.uniform(4e5, 9e5)       # N/m
        zeta = rng.uniform(0.02, 0.08)  # damping ratio
        c = zeta * 2 * np.sqrt(k * m)
        F0 = rng.uniform(50, 150)       # N

        wn_true = np.sqrt(k / m)
        # Excitation frequency: sampled broadly around wn to get all risk bands
        r = rng.uniform(0.5, 1.8)
        w_excite = r * wn_true

        x, wn, zeta_actual = sdof_forced_response(t, m, c, k, F0, w_excite)
        x += rng.normal(0, 0.02 * np.max(np.abs(x)) + 1e-6, size=len(t))  # sensor noise

        label = risk_label(r)
        signals.append(x)
        rows.append({
            "rms": np.sqrt(np.mean(x**2)),
            "peak": np.max(np.abs(x)),
            "crest_factor": np.max(np.abs(x)) / (np.sqrt(np.mean(x**2)) + 1e-9),
            "kurtosis": kurtosis(x),
            "excite_freq_hz": w_excite / (2*np.pi),
            "label": label,
            "true_ratio": r,
        })
    return pd.DataFrame(rows), np.array(signals), t

def build_and_evaluate():
    df, signals, t = simulate_dataset()
    print(f"Simulated {len(df)} machine samples")
    print(df["label"].value_counts().to_string())

    X = df[["rms", "peak", "crest_factor", "kurtosis", "excite_freq_hz"]]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc*100:.1f}%")
    print(classification_report(y_test, y_pred))

    # Plot: amplitude vs frequency ratio (classic resonance curve) + confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    colors = {"safe": "#5fc37a", "caution": "#e8a33d", "critical": "#e8615d"}
    for label in ["safe", "caution", "critical"]:
        sub = df[df["label"] == label]
        ax.scatter(sub["true_ratio"], sub["rms"], s=10, alpha=0.6, color=colors[label], label=label)
    ax.set_xlabel("Frequency ratio r = excitation / natural frequency")
    ax.set_ylabel("RMS vibration amplitude")
    ax.set_title("Resonance curve: amplitude vs frequency ratio")
    ax.axvline(1.0, color="black", linestyle="--", alpha=0.4, label="r=1 (resonance)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    labels_order = ["safe", "caution", "critical"]
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    ax2 = axes[1]
    im = ax2.imshow(cm, cmap="Oranges")
    ax2.set_xticks(range(3)); ax2.set_yticks(range(3))
    ax2.set_xticklabels(labels_order); ax2.set_yticklabels(labels_order)
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title(f"Risk Classification (Acc: {acc*100:.1f}%)")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, cm[i,j], ha="center", va="center",
                      color="white" if cm[i,j] > cm.max()/2 else "black")
    plt.colorbar(im, ax=ax2)

    plt.tight_layout()
    plt.savefig("results/resonance_drift_results.png", dpi=130)
    print("Saved results/resonance_drift_results.png")
    return clf, acc

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    build_and_evaluate()
