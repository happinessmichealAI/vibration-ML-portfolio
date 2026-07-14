"""
generate_data.py
Generates synthetic bearing vibration signals for 4 conditions:
  - Healthy
  - Inner race fault
  - Outer race fault
  - Ball fault

Physics basis (ties back to MEE 521 theory):
Each condition = base shaft rotation vibration (SDOF-like sinusoid at
shaft frequency) + a fault-specific impulse train (energy released each
time a defect strikes a contact surface) + random noise.

Fault characteristic frequencies (standard bearing fault formulas):
  BPFO (Ball Pass Frequency Outer) = (N/2) * fr * (1 - d/D*cos(phi))
  BPFI (Ball Pass Frequency Inner) = (N/2) * fr * (1 + d/D*cos(phi))
  BSF  (Ball Spin Frequency)       = (D/2d) * fr * (1 - (d/D*cos(phi))^2)

We use a common bearing geometry (SKF 6205, same as CWRU dataset) so
this synthetic data is realistic and directly comparable when we later
swap in real CWRU data.
"""

import numpy as np
import json
import os

# ---- Bearing geometry (SKF 6205 - matches CWRU dataset bearing) ----
N_BALLS = 9
BALL_DIA = 0.3126      # inches
PITCH_DIA = 1.537      # inches
CONTACT_ANGLE = 0      # degrees, assume 0 (radial load)

FS = 12000             # sampling frequency (Hz) - matches CWRU 12kHz setting
DURATION = 2.0         # seconds per sample
SHAFT_RPM = 1750        # typical motor speed used in CWRU tests
FR = SHAFT_RPM / 60.0   # shaft rotation frequency (Hz)

def bearing_fault_freqs(fr):
    d, D, phi = BALL_DIA, PITCH_DIA, np.radians(CONTACT_ANGLE)
    ratio = (d / D) * np.cos(phi)
    bpfo = (N_BALLS / 2) * fr * (1 - ratio)
    bpfi = (N_BALLS / 2) * fr * (1 + ratio)
    bsf = (D / (2 * d)) * fr * (1 - ratio ** 2)
    return bpfo, bpfi, bsf

BPFO, BPFI, BSF = bearing_fault_freqs(FR)

def make_signal(condition, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)

    # Base vibration: shaft rotation + a couple of harmonics (like an SDOF
    # system responding at its natural frequency plus shaft frequency)
    signal = 0.3 * np.sin(2 * np.pi * FR * t)
    signal += 0.1 * np.sin(2 * np.pi * FR * 2 * t)

    # Structural resonance component (SDOF response, e.g. housing ωn ~ 3000 Hz)
    wn = 3000
    zeta = 0.02
    signal += 0.05 * np.exp(-zeta * 2 * np.pi * wn * (t % (1/FR))) * \
              np.sin(2 * np.pi * wn * t)

    fault_freq_map = {
        "healthy": None,
        "inner_race": BPFI,
        "outer_race": BPFO,
        "ball": BSF,
    }
    fault_freq = fault_freq_map[condition]

    if fault_freq is not None:
        # Impulse train at the fault characteristic frequency, each impulse
        # excites the structural resonance (classic bearing fault signature)
        impulse_period = 1 / fault_freq
        impulse_times = np.arange(0, DURATION, impulse_period)
        impulse_times += rng.normal(0, impulse_period * 0.02, size=len(impulse_times))  # slip jitter
        for it in impulse_times:
            if it < 0 or it > DURATION:
                continue
            tau = t - it
            mask = (tau >= 0) & (tau < 0.01)
            envelope = np.exp(-tau[mask] * 800)  # fast decay after impact
            signal[mask] += 0.6 * envelope * np.sin(2 * np.pi * wn * tau[mask])

    # Measurement noise
    signal += rng.normal(0, 0.05, size=len(t))
    return t, signal

def build_dataset(n_per_class=40, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    conditions = ["healthy", "inner_race", "outer_race", "ball"]
    all_signals = []
    all_labels = []
    seed = 0
    for cond in conditions:
        for i in range(n_per_class):
            t, sig = make_signal(cond, seed)
            all_signals.append(sig)
            all_labels.append(cond)
            seed += 1
    all_signals = np.array(all_signals)
    np.save(os.path.join(out_dir, "signals.npy"), all_signals)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(all_labels, f)
    meta = {"fs": FS, "duration": DURATION, "fr": FR,
            "bpfo": BPFO, "bpfi": BPFI, "bsf": BSF,
            "conditions": conditions, "n_per_class": n_per_class}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Generated {len(all_signals)} signals across {len(conditions)} classes")
    print(f"Shaft freq (fr): {FR:.2f} Hz")
    print(f"BPFO: {BPFO:.2f} Hz | BPFI: {BPFI:.2f} Hz | BSF: {BSF:.2f} Hz")
    return all_signals, all_labels, meta

if __name__ == "__main__":
    build_dataset()
