# Bearing Fault Detection from Vibration Signals

Classifies bearing condition (healthy / inner race fault / outer race fault / ball fault) from
raw accelerometer data, using real data from the
[CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter).

**Live demo:** open [`dashboard/bearing_monitor_dashboard.html`](dashboard/bearing_monitor_dashboard.html)
in a browser — a simulated real-time monitoring session streaming through healthy → ball →
inner race → outer race conditions, using files the model never saw during training.

## Why this module is worth reading (the honest version)

Most bearing-fault-classification demos report one number and stop. This one shows the process
of getting a *trustworthy* number, including the mistake that almost produced a fake one.

**First pass:** window-level random train/test split → **100% accuracy.**
Looked great. It was wrong. Overlapping sliding windows from the same recording end up in both
train and test sets, so the model was partly recognizing signal it had already memorized —
classic **data leakage**.

**Fix:** split by *source file*, not by window, so no recording ever appears in both sets.
Re-tested with Leave-One-File-Out cross-validation (train on N-1 files, test on the file held
out, repeat for every file) → accuracy dropped to **45%**, and it dropped for a specific,
diagnosable reason: the original features (RMS, peak, std) mostly encoded fault *severity*
(how energetic the vibration is), not fault *location* — so the model couldn't generalize past
the severities it had already seen.

**Real fix:** added **envelope spectrum analysis** — the technique real vibration analysts use,
straight out of the bearing fault frequency formulas (BPFO / BPFI / BSF) covered in classical
vibration theory. This measures *where* in the frequency spectrum the impact energy is
concentrated, independent of how loud it is. Combined with a larger, more diverse file set
(48 independent recordings across 4 defect severities × 4 load levels), honest accuracy came
back up to **99.0%** — this time because the model actually learned the right thing.

That progression (100% fake → 45% honest-but-limited → 99% honest-and-earned) is the actual
deliverable of this module, not just the final number.

## Results

| Metric | Value |
|---|---|
| Evaluation method | Leave-One-File-Out CV, 48 independent recordings |
| Overall pooled accuracy | 99.0% |
| Healthy recall | 100% |
| Inner race recall | 100% |
| Ball fault recall | 99.8% |
| Outer race recall | 96.3% |
| Held-out streaming test (never touched in training) | 98.7% |

![Confusion matrix and feature importance](results/classifier_results.png)

The top features are `env_energy_at_bpfi` and `env_energy_at_bpfo` — energy concentrated at the
theoretical inner/outer race fault frequencies — confirming the model is using physically
meaningful signal, not a shortcut.

![Real vibration signatures across conditions](results/signal_comparison_data_real.png)

## Pipeline

```
raw .mat files (CWRU)
      │
      ▼
src/load_cwru.py          segment into windows, track source file + RPM per file
      │
      ▼
src/extract_features.py   time-domain stats (RMS, kurtosis, crest factor)
                           + frequency-domain (spectral centroid, band energy)
                           + envelope spectrum analysis (Hilbert transform,
                             energy at BPFO/BPFI/BSF from bearing geometry)
      │
      ▼
src/train_classifier.py   Random Forest, Leave-One-File-Out CV, confusion matrix
      │
      ▼
src/simulate_streaming.py sliding-window inference on fully held-out files
      │
      ▼
dashboard/*.html           live-monitoring visualization
```

## Setup

```bash
pip install -r ../requirements.txt
python src/download_data.py        # tells you what to download and where from
python src/load_cwru.py            # segments raw data into windows
python src/extract_features.py data_real
python src/train_classifier.py data_real
python src/simulate_streaming.py   # builds the data for the dashboard
```

Then open `dashboard/bearing_monitor_dashboard.html` in a browser.

`src/generate_data.py` also produces physics-based synthetic vibration data (no download
needed) if you want to explore the pipeline without pulling the real dataset first.

## Limitations

- **Trained on one bearing model** (SKF 6205, per CWRU's rig). Deploying on a different machine
  requires that bearing's own geometry (ball count, diameters) plugged into the same BPFO/BPFI/BSF
  formulas — the math generalizes, this specific trained model does not.
- **No anomaly detection for unknown fault types.** The classifier can only predict the four
  classes it was trained on. A real deployment should pair this with an autoencoder trained only
  on healthy data, so *any* deviation gets flagged even if it doesn't match a known fault
  signature.
- **CWRU + Random Forest + envelope analysis is a well-established combination** in the
  literature — the contribution here is a carefully validated implementation and an honest
  account of the leakage pitfall, not a novel method.
