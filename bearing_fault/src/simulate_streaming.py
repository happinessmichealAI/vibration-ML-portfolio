"""
simulate_streaming.py
Builds a realistic "monitoring session": one continuous stream that starts
healthy and transitions through different fault conditions, like a machine
degrading over time. Uses files COMPLETELY held out of training (not just
held out per-fold) for an honest test of the final deployable model.

Slides a window across the stream, classifies each window, and records
time-stamped predictions + confidence + raw signal for the dashboard.
"""

import numpy as np
import scipy.io as sio
import pandas as pd
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from extract_features import extract_features_from_window, bearing_fault_freqs

FS = 12000
WINDOW_SIZE = 4800
HOP = 1200  # smaller hop than training -> smoother "streaming" feel
BEARING_GEOM = {"n_balls": 9, "ball_dia_in": 0.3126, "pitch_dia_in": 1.537, "contact_angle_deg": 0}

# Files held out ENTIRELY from training for this demo -- a true unseen test
STREAM_FILES = [
    ("healthy",    "cwru_extract/normal_baseline/Normal_3.mat"),
    ("ball",       "cwru_extract/12k_drive_end/B021_3.mat"),
    ("inner_race", "cwru_extract/12k_drive_end/IR021_3.mat"),
    ("outer_race", "cwru_extract/12k_drive_end/OR021at6_3.mat"),
]

def find_de_key(mat):
    for k in mat:
        if k.endswith("_DE_time"):
            return k
def find_rpm_key(mat):
    for k in mat:
        if k.endswith("RPM"):
            return k

def build_stream():
    segments = []
    true_labels = []
    seg_len = 6 * FS  # 6 seconds of each condition
    rpms = []
    for label, path in STREAM_FILES:
        mat = sio.loadmat(path)
        sig = mat[find_de_key(mat)].flatten()
        rpm_key = find_rpm_key(mat)
        rpm = float(mat[rpm_key].flatten()[0]) if rpm_key else 1750.0
        sig = sig[:seg_len]
        segments.append(sig)
        true_labels.append((label, len(sig), rpm))
    stream = np.concatenate(segments)
    return stream, true_labels

def retrain_excluding_stream_files():
    """Retrain the final model excluding the exact files used in the stream,
    so this is a genuinely honest held-out test, not just leave-one-file-out."""
    df = pd.read_csv("data_real/features.csv")
    stream_basenames = {p.split("/")[-1] for _, p in STREAM_FILES}
    mask = ~df["source_file"].isin(stream_basenames)
    X = df.loc[mask].drop(columns=["label", "source_file"])
    y = df.loc[mask, "label"]
    clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=8)
    clf.fit(X, y)
    print(f"Retrained model on {len(X)} windows, excluding {stream_basenames}")
    return clf, list(X.columns)

def run_simulation():
    stream, true_labels = build_stream()
    clf, feature_cols = retrain_excluding_stream_files()

    # Figure out ground truth label + RPM for each sample offset
    boundaries = []
    pos = 0
    for label, length, rpm in true_labels:
        boundaries.append((pos, pos + length, label, rpm))
        pos += length

    def ground_truth_at(sample_idx):
        for start, end, label, rpm in boundaries:
            if start <= sample_idx < end:
                return label, rpm
        return true_labels[-1][0], true_labels[-1][2]

    results = []
    pos = 0
    while pos + WINDOW_SIZE <= len(stream):
        window = stream[pos:pos + WINDOW_SIZE]
        true_label, rpm = ground_truth_at(pos + WINDOW_SIZE // 2)
        fr = rpm / 60.0

        feats = extract_features_from_window(window, FS, fr=fr, bearing_geom=BEARING_GEOM)
        X_row = pd.DataFrame([feats])[feature_cols]
        pred = clf.predict(X_row)[0]
        proba = clf.predict_proba(X_row)[0]
        proba_dict = dict(zip(clf.classes_, proba))

        results.append({
            "t": pos / FS,
            "true_label": true_label,
            "pred_label": pred,
            "correct": bool(pred == true_label),
            "proba": {k: round(float(v), 4) for k, v in proba_dict.items()},
            "rms": round(float(feats["rms"]), 4),
            # downsample raw waveform for the dashboard (every 8th sample)
            "wave": [round(float(v), 4) for v in window[::16]],
        })
        pos += HOP

    acc = np.mean([r["correct"] for r in results])
    print(f"Streaming simulation: {len(results)} windows, {len(stream)/FS:.1f}s total")
    print(f"Overall streaming accuracy on fully unseen files: {acc*100:.1f}%")

    with open("data_real/stream_results.json", "w") as f:
        json.dump({
            "fs": FS,
            "window_size": WINDOW_SIZE,
            "hop": HOP,
            "classes": list(clf.classes_),
            "segment_boundaries": [(s/FS, e/FS, l) for s, e, l, _ in boundaries],
            "results": results,
        }, f)
    print("Saved data_real/stream_results.json")
    return results

if __name__ == "__main__":
    run_simulation()
