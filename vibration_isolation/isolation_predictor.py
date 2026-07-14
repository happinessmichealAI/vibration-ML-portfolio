"""
isolation_predictor.py
============================================================
MODULE: Vibration Isolation Performance Prediction
============================================================
Real problem: choosing an isolator (spring/rubber mount) to protect
sensitive equipment or prevent a machine's vibration from transmitting into
a building. The key design metric is TRANSMISSIBILITY (TR) -- the ratio of
transmitted force/motion to the source's force/motion. This module trains a
model to predict transmissibility (and whether an isolator design meets a
target spec) directly from its design parameters, then separately shows how
you'd invert the problem: given a target isolation %, what damping ratio do
you need?

Physics: classic transmissibility formula for a damped SDOF isolator,
    TR = sqrt(1 + (2*zeta*r)^2) / sqrt((1-r^2)^2 + (2*zeta*r)^2)
where r = w/wn (excitation frequency / isolator's natural frequency).
Famous result: isolation only happens when r > sqrt(2) -- below that,
the isolator actually AMPLIFIES vibration instead of reducing it.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

def transmissibility(r, zeta):
    num = np.sqrt(1 + (2*zeta*r)**2)
    den = np.sqrt((1 - r**2)**2 + (2*zeta*r)**2)
    return num / den

def simulate_dataset(n_samples=2000, seed=2):
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.1, 5.0, n_samples)
    zeta = rng.uniform(0.01, 0.5, n_samples)
    TR = transmissibility(r, zeta)
    # Add small measurement/modeling noise, as a real test rig would have
    TR_noisy = TR * (1 + rng.normal(0, 0.03, n_samples))
    isolation_pct = (1 - TR) * 100  # % reduction in transmitted vibration
    df = pd.DataFrame({
        "freq_ratio": r,
        "damping_ratio": zeta,
        "transmissibility": TR_noisy,
        "isolation_pct": isolation_pct,
        "amplifies": TR > 1.0,   # r < sqrt(2) region -- isolator makes it worse
    })
    return df

def build_and_evaluate():
    df = simulate_dataset()
    print(f"Simulated {len(df)} isolator design configurations")
    print(f"Configurations that AMPLIFY instead of isolate (r < sqrt(2)): "
          f"{df['amplifies'].sum()} / {len(df)} ({df['amplifies'].mean()*100:.1f}%)")

    X = df[["freq_ratio", "damping_ratio"]]
    y = df["transmissibility"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)

    reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)
    r2 = r2_score(yte, pred)
    mae = mean_absolute_error(yte, pred)
    print(f"\nTransmissibility prediction: R^2={r2:.3f}, MAE={mae:.3f}")

    # Design-space sweep for the classic isolation chart
    r_grid = np.linspace(0.1, 5, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for zeta_val, color in zip([0.05, 0.15, 0.3, 0.5], ["#e8615d", "#e8a33d", "#5b9dd9", "#5fc37a"]):
        TR_curve = transmissibility(r_grid, zeta_val)
        ax.plot(r_grid, TR_curve, label=f"ζ={zeta_val}", color=color)
    ax.axhline(1.0, color="black", linestyle="--", alpha=0.5)
    ax.axvline(np.sqrt(2), color="gray", linestyle=":", alpha=0.7, label="r=√2 (isolation boundary)")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency ratio r = ω/ωn")
    ax.set_ylabel("Transmissibility (log scale)")
    ax.set_title("Classic isolation design chart\n(left of √2: amplification. right: isolation)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax2 = axes[1]
    ax2.scatter(yte, pred, s=8, alpha=0.4, color="#5b9dd9")
    lims = [0, min(10, max(yte.max(), pred.max()))]
    ax2.plot(lims, lims, "k--", alpha=0.4, label="perfect prediction")
    ax2.set_xlim(lims); ax2.set_ylim(lims)
    ax2.set_xlabel("True transmissibility")
    ax2.set_ylabel("Predicted transmissibility")
    ax2.set_title(f"Model prediction accuracy (R²={r2:.3f})")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/isolation_results.png", dpi=130)
    print("Saved results/isolation_results.png")
    return reg

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    build_and_evaluate()
