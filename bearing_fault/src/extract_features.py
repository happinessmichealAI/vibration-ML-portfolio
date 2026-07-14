"""
extract_features.py
Turns each raw vibration window into a small set of numerical features
that summarize its condition -- this is what the classifier actually learns from.

Time-domain features (classic vibration health indicators):
  - RMS: overall vibration energy/amplitude
  - Peak: max absolute amplitude
  - Crest factor: peak/RMS -- rises sharply when impulsive faults appear
  - Kurtosis: "spikiness" of the signal -- very sensitive to impulsive
    bearing faults (healthy signals ~ Gaussian, kurtosis ~3; faulty
    signals have heavy tails, kurtosis >> 3)
  - Skewness: asymmetry of the signal distribution

Frequency-domain features:
  - Peak frequency: dominant frequency in the spectrum
  - Spectral centroid: "center of mass" of the spectrum -- shifts as
    higher-frequency fault energy appears
  - Spectral energy in low/mid/high bands: coarse frequency fingerprint
"""

import numpy as np
import json
import pandas as pd
import os
from scipy.stats import kurtosis, skew
from scipy.fft import rfft, rfftfreq
from scipy.signal import hilbert
import sys

def bearing_fault_freqs(fr, n_balls, ball_dia, pitch_dia, contact_angle_deg=0):
    """BPFO/BPFI/BSF from bearing geometry -- same formulas used in generate_data.py."""
    ratio = (ball_dia / pitch_dia) * np.cos(np.radians(contact_angle_deg))
    bpfo = (n_balls / 2) * fr * (1 - ratio)
    bpfi = (n_balls / 2) * fr * (1 + ratio)
    bsf = (pitch_dia / (2 * ball_dia)) * fr * (1 - ratio ** 2)
    return bpfo, bpfi, bsf

def band_energy_ratio(freqs, mags, target_freq, tolerance_hz=7.0):
    """Fraction of total spectral energy falling within +/- tolerance of target_freq.
    This is a RATIO (0 to 1), so unlike raw energy it doesn't scale up just
    because a fault is more severe -- it captures WHERE the energy is
    concentrated, not how much there is."""
    total = np.sum(mags ** 2) + 1e-12
    band_mask = np.abs(freqs - target_freq) <= tolerance_hz
    band = np.sum(mags[band_mask] ** 2)
    return band / total

def extract_features_from_window(sig, fs, fr=None, bearing_geom=None):
    feats = {}

    # ---- Time domain ----
    feats["rms"] = np.sqrt(np.mean(sig ** 2))
    feats["peak"] = np.max(np.abs(sig))
    feats["crest_factor"] = feats["peak"] / (feats["rms"] + 1e-12)
    feats["kurtosis"] = kurtosis(sig)
    feats["skewness"] = skew(sig)
    feats["std"] = np.std(sig)

    # ---- Frequency domain (raw spectrum) ----
    N = len(sig)
    yf = np.abs(rfft(sig)) / N
    xf = rfftfreq(N, 1 / fs)

    feats["peak_freq"] = xf[np.argmax(yf)]
    feats["spectral_centroid"] = np.sum(xf * yf) / (np.sum(yf) + 1e-12)

    total_energy = np.sum(yf ** 2) + 1e-12
    low_mask = xf < 200
    mid_mask = (xf >= 200) & (xf < 1000)
    high_mask = xf >= 1000
    feats["energy_low"] = np.sum(yf[low_mask] ** 2) / total_energy
    feats["energy_mid"] = np.sum(yf[mid_mask] ** 2) / total_energy
    feats["energy_high"] = np.sum(yf[high_mask] ** 2) / total_energy

    # ---- Envelope spectrum analysis (the real bearing-diagnostics technique) ----
    # Bearing impacts excite high-frequency structural resonance in short
    # bursts. The impact RATE (BPFO/BPFI/BSF) shows up not in the raw
    # spectrum but in the spectrum of the signal's AMPLITUDE ENVELOPE.
    # This is the standard method real vibration analysts use to find
    # which part of the bearing is damaged.
    envelope = np.abs(hilbert(sig))
    envelope = envelope - np.mean(envelope)  # remove DC before FFT
    ef = np.abs(rfft(envelope)) / N
    exf = rfftfreq(N, 1 / fs)

    if fr is not None and bearing_geom is not None:
        bpfo, bpfi, bsf = bearing_fault_freqs(
            fr, bearing_geom["n_balls"], bearing_geom["ball_dia_in"],
            bearing_geom["pitch_dia_in"], bearing_geom["contact_angle_deg"]
        )
        # These ratios are the key new features: energy concentrated at
        # each theoretical fault frequency, as a FRACTION of total energy
        # -- normalized, so it doesn't just track overall severity/amplitude.
        feats["env_energy_at_bpfo"] = band_energy_ratio(exf, ef, bpfo)
        feats["env_energy_at_bpfi"] = band_energy_ratio(exf, ef, bpfi)
        feats["env_energy_at_bsf"] = band_energy_ratio(exf, ef, bsf)
        # Also check the 2nd harmonic of each -- real fault impacts are
        # rarely perfectly sinusoidal, so harmonic energy is a strong tell
        feats["env_energy_at_2xbpfo"] = band_energy_ratio(exf, ef, 2 * bpfo)
        feats["env_energy_at_2xbpfi"] = band_energy_ratio(exf, ef, 2 * bpfi)
        feats["env_energy_at_2xbsf"] = band_energy_ratio(exf, ef, 2 * bsf)
    else:
        feats["env_energy_at_bpfo"] = 0.0
        feats["env_energy_at_bpfi"] = 0.0
        feats["env_energy_at_bsf"] = 0.0
        feats["env_energy_at_2xbpfo"] = 0.0
        feats["env_energy_at_2xbpfi"] = 0.0
        feats["env_energy_at_2xbsf"] = 0.0

    return feats

def build_feature_table(data_dir):
    signals = np.load(f"{data_dir}/signals.npy")
    labels = json.load(open(f"{data_dir}/labels.json"))
    meta = json.load(open(f"{data_dir}/meta.json"))
    fs = meta["fs"]
    bearing_geom = meta.get("bearing_geometry")

    sources_path = f"{data_dir}/sources.json"
    sources = json.load(open(sources_path)) if os.path.exists(sources_path) else [None] * len(labels)

    rpms_path = f"{data_dir}/file_rpms.json"
    file_rpms = json.load(open(rpms_path)) if os.path.exists(rpms_path) else {}

    rows = []
    for sig, label, source in zip(signals, labels, sources):
        fr = (file_rpms[source] / 60.0) if source in file_rpms else None
        feats = extract_features_from_window(sig, fs, fr=fr, bearing_geom=bearing_geom)
        feats["label"] = label
        feats["source_file"] = source
        rows.append(feats)

    df = pd.DataFrame(rows)
    out_path = f"{data_dir}/features.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} feature rows to {out_path}")
    print(f"\nFeature summary by class (mean values):")
    print(df.groupby("label").mean(numeric_only=True).round(4).to_string())
    return df

if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data_real"
    build_feature_table(data_dir)
