"""
load_cwru.py
Loads real CWRU bearing .mat files, segments them into fixed-length windows,
and outputs the same signals.npy / labels.json / meta.json format that
generate_data.py produced -- so the rest of the pipeline (feature extraction,
classifier) doesn't need to change at all.

CWRU file variable naming pattern: X{ID}_DE_time, X{ID}_FE_time, X{ID}RPM
where {ID} is a numeric file ID that differs per file.
"""

import numpy as np
import scipy.io as sio
import json
import os
import glob

FS = 12000          # 12k drive end sampling rate
WINDOW_SIZE = 4800   # 0.4 sec windows -> 2.5 Hz frequency resolution
                     # (was 2400/0.2s -> 5 Hz resolution, too coarse to
                     # reliably resolve BPFO/BPFI/BSF which sit close
                     # together and shift slightly with RPM between files)
                     # we'll use overlapping windows to get more samples

import glob as _glob

def _files(pattern):
    return sorted(_glob.glob(pattern))

FILES = {
    "healthy": _files("cwru_extract/normal_baseline/Normal_*.mat"),
    "inner_race": (
        _files("cwru_extract/12k_drive_end/IR007_*.mat") +
        _files("cwru_extract/12k_drive_end/IR014_*.mat") +
        _files("cwru_extract/12k_drive_end/IR021_*.mat") +
        _files("cwru_extract/12k_drive_end/IR028_*.mat")
    ),
    "outer_race": (
        _files("cwru_extract/12k_drive_end/OR007at6_*.mat") +
        _files("cwru_extract/12k_drive_end/OR014at6_*.mat") +
        _files("cwru_extract/12k_drive_end/OR021at6_*.mat")
    ),
    "ball": (
        _files("cwru_extract/12k_drive_end/B007_*.mat") +
        _files("cwru_extract/12k_drive_end/B014_*.mat") +
        _files("cwru_extract/12k_drive_end/B021_*.mat") +
        _files("cwru_extract/12k_drive_end/B028_*.mat")
    ),
}

def find_de_key(mat_dict):
    """Find the drive-end time series key regardless of numeric ID prefix."""
    for k in mat_dict:
        if k.endswith("_DE_time"):
            return k
    raise KeyError("No _DE_time variable found")

def find_rpm_key(mat_dict):
    for k in mat_dict:
        if k.endswith("RPM"):
            return k
    return None

def load_and_segment(filepath, window_size=WINDOW_SIZE, overlap=0.5, max_windows=40):
    mat = sio.loadmat(filepath)
    de_key = find_de_key(mat)
    signal = mat[de_key].flatten()

    rpm_key = find_rpm_key(mat)
    rpm = float(mat[rpm_key].flatten()[0]) if rpm_key else 1750.0  # fallback typical value

    step = int(window_size * (1 - overlap))
    windows = []
    start = 0
    while start + window_size <= len(signal) and len(windows) < max_windows:
        windows.append(signal[start:start + window_size])
        start += step
    return np.array(windows), rpm

def build_dataset(out_dir="data_real"):
    os.makedirs(out_dir, exist_ok=True)
    all_signals = []
    all_labels = []
    all_sources = []
    file_rpms = {}

    for condition, filepaths in FILES.items():
        for filepath in filepaths:
            if not os.path.exists(filepath):
                print(f"WARNING: {filepath} not found, skipping")
                continue
            windows, rpm = load_and_segment(filepath)
            all_signals.append(windows)
            all_labels.extend([condition] * len(windows))
            source_id = os.path.basename(filepath)
            all_sources.extend([source_id] * len(windows))
            file_rpms[source_id] = rpm
            print(f"{condition:12s} | {source_id:20s} -> {len(windows)} windows | RPM={rpm:.1f}")

    all_signals = np.vstack(all_signals)
    np.save(os.path.join(out_dir, "signals.npy"), all_signals)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(all_labels, f)
    with open(os.path.join(out_dir, "sources.json"), "w") as f:
        json.dump(all_sources, f)
    with open(os.path.join(out_dir, "file_rpms.json"), "w") as f:
        json.dump(file_rpms, f, indent=2)

    meta = {
        "fs": FS,
        "window_size": WINDOW_SIZE,
        "conditions": list(FILES.keys()),
        "source": "CWRU real data (12k Drive End, multiple defect severities: 0.007/0.014/0.021 in)",
        "bearing_geometry": {
            "n_balls": 9, "ball_dia_in": 0.3126, "pitch_dia_in": 1.537, "contact_angle_deg": 0,
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nTotal: {len(all_signals)} real signal windows across {len(FILES)} classes, "
          f"from {len(set(all_sources))} independent recording files")
    return all_signals, all_labels, meta

if __name__ == "__main__":
    build_dataset()
