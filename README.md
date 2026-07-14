# Vibration Theory + Machine Learning

Five machine-learning modules, each tackling a real vibration engineering problem covered in
classical vibration theory (SDOF/MDOF forced vibration, resonance, bearing fault frequencies,
transmissibility, dynamic absorbers), each validated honestly rather than optimized for a
headline number.

| # | Module | Problem | Data | Technique | Result |
|---|---|---|---|---|---|
| 1 | [`bearing_fault/`](bearing_fault/) | Classify bearing condition from vibration | **Real** (CWRU accelerometer data) | Random Forest + envelope spectrum analysis | 99.0% (leave-one-file-out CV) |
| 2 | [`resonance_drift/`](resonance_drift/) | Flag rising resonance risk as natural frequency drifts | Synthetic (SDOF forced response) | Random Forest classifier | 79.6% (3-band risk classification) |
| 3 | [`imbalance_whirling/`](imbalance_whirling/) | Estimate rotor imbalance severity from vibration | Synthetic (rotating unbalance response) | Random Forest regressor + classifier | R²=0.43 (see honest limitations below) |
| 4 | [`vibration_isolation/`](vibration_isolation/) | Predict isolator transmissibility | Synthetic (transmissibility theory) | Random Forest regressor | R²=0.94 |
| 5 | [`dynamic_absorber/`](dynamic_absorber/) | Auto-tune a tuned mass damper | Synthetic (2-DOF forced vibration) | Genetic algorithm optimization | 98.9% vibration reduction |

**Live demo:** [`bearing_fault/dashboard/bearing_monitor_dashboard.html`](bearing_fault/dashboard/bearing_monitor_dashboard.html)
— open in a browser for a simulated real-time monitoring session.

---

## Why only Module 1 uses real data

Bearing fault diagnosis has a free, labeled, widely-used public benchmark (CWRU Bearing Data
Center) because bearing failure is the most common failure mode in rotating machinery and has
had significant academic attention. **Resonance drift, rotor imbalance, isolator design, and
absorber tuning have no equivalent off-the-shelf dataset** — collecting one requires a physical
test rig. Modules 2-5 use synthetic data generated directly from the governing physics equations
instead. This is a legitimate and common approach (it's how you'd validate a method before
committing to expensive data collection), but it's a different kind of evidence than Module 1's
real-world validation, and the README for each module says so explicitly.

## The methodology story (why Module 1 is the centerpiece)

Module 1 was built in stages, and the mistakes are part of the writeup on purpose:

1. **First pass**: window-level random train/test split → **100% accuracy**. Wrong — overlapping
   windows from the same recording leaked into both train and test.
2. **Fix**: split by source file instead → accuracy dropped to a *real* **45%**, revealing that
   the original features (RMS, peak) mostly encoded fault *severity*, not fault *location*.
3. **Real fix**: added envelope spectrum analysis (Hilbert transform + energy at the theoretical
   BPFO/BPFI/BSF bearing fault frequencies) and expanded to 48 independent recordings → **99.0%**,
   this time because the model learned the physically correct signal.

Full detail in [`bearing_fault/README.md`](bearing_fault/README.md).

## Module summaries

### 1. Bearing Fault Detection (real data)
Classifies healthy / inner race / outer race / ball bearing faults from real CWRU accelerometer
recordings. See [`bearing_fault/README.md`](bearing_fault/README.md) for full methodology,
results, and the live monitoring dashboard.

### 2. Resonance Drift Detection (synthetic)
A machine's natural frequency isn't fixed — wear and thermal effects shift it over time. This
module simulates SDOF forced vibration across a swept frequency ratio and classifies resonance
risk (safe/caution/critical) from vibration signature alone, without knowing the natural
frequency in advance. 79.6% accuracy; errors cluster at adjacent risk-band boundaries (never
confuses "safe" with "critical" directly) — a physically sensible failure mode.

```bash
cd resonance_drift && python3 resonance_drift.py
```

### 3. Whirling Shaft / Rotor Imbalance Severity (synthetic)
Simulates the classic rotating-unbalance response and attempts to estimate imbalance severity
(g·mm) from vibration alone. **Honest result: R²=0.43, moderate accuracy.** This isn't a bug —
it's a genuine finding: without knowing a machine's own mount stiffness and damping (which
aren't observable from a single vibration snapshot), absolute severity is only partially
identifiable from generic features. Real systems solve this with **per-machine calibration**
(comparing against that specific machine's own healthy baseline) rather than a universal model.
That's a legitimate direction for future work on this module.

```bash
cd imbalance_whirling && python3 imbalance_severity.py
```

### 4. Vibration Isolation Performance (synthetic)
Predicts isolator transmissibility from frequency ratio and damping ratio. Reproduces the
classic isolation design chart, including the well-known result that isolators *amplify*
vibration below r=√2 rather than reducing it. R²=0.94 — legitimately strong, because this is a
clean deterministic physics relationship rather than a noisy diagnostic problem.

```bash
cd vibration_isolation && python3 isolation_predictor.py
```

### 5. Dynamic Absorber Auto-Tuning (synthetic, optimization not classification)
Uses a genetic algorithm to automatically find the mass ratio, frequency ratio, and damping
ratio for a tuned mass damper (like Taipei 101's) that minimizes a primary structure's peak
vibration amplitude near resonance. Converges to a 98.9% reduction in peak amplitude, landing
near the classic Den Hartog optimal-tuning region — a genuine example of AI-driven design
optimization replacing manual trial-and-error.

```bash
cd dynamic_absorber && python3 absorber_tuning.py
```

## Setup

```bash
pip install -r requirements.txt
```

Each module is self-contained and runs independently — see the command under each summary above.
Module 1 additionally requires downloading the real CWRU dataset; see
[`bearing_fault/README.md`](bearing_fault/README.md) for instructions.

## Background

Grounded in classical vibration theory: SDOF/MDOF free and forced vibration, resonance,
transmissibility, bearing fault frequency formulas (BPFO/BPFI/BSF), and dynamic absorber design.

## Limitations, honestly

- Modules 2, 3, 5 have never been validated against real sensor data — they're physics-correct
  simulations, which is a meaningfully different (weaker) form of evidence than Module 1.
- Module 3's moderate accuracy reflects a genuine identifiability limitation, not a modeling
  failure — flagged rather than hidden.
- None of these models have been tested on a machine or bearing outside the specific parameter
  ranges simulated/trained on.

## License

MIT — see [LICENSE](LICENSE).
