import numpy as np
import matplotlib.pyplot as plt
import json
from scipy.fft import rfft, rfftfreq

import sys
data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"

signals = np.load(f"{data_dir}/signals.npy")
labels = json.load(open(f"{data_dir}/labels.json"))
meta = json.load(open(f"{data_dir}/meta.json"))
fs = meta["fs"]
conditions = meta["conditions"]

fig, axes = plt.subplots(4, 2, figsize=(13, 11))
fig.suptitle("Synthetic Bearing Vibration Signatures: Time Domain vs. Frequency Domain",
             fontsize=13, fontweight="bold")

for i, cond in enumerate(conditions):
    idx = labels.index(cond)  # first sample of this class
    sig = signals[idx]
    t = np.arange(len(sig)) / fs

    # Time domain - just show first 0.2s so impulses are visible
    ax = axes[i, 0]
    mask = t < 0.2
    ax.plot(t[mask], sig[mask], linewidth=0.8, color="#2563eb")
    ax.set_title(f"{cond.replace('_',' ').title()} — Time Domain")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.3)

    # Frequency domain
    N = len(sig)
    yf = np.abs(rfft(sig)) / N
    xf = rfftfreq(N, 1 / fs)
    ax2 = axes[i, 1]
    fmask = xf < 500  # focus on the range where fault freqs live
    ax2.plot(xf[fmask], yf[fmask], linewidth=0.8, color="#dc2626")
    ax2.set_title(f"{cond.replace('_',' ').title()} — Frequency Spectrum")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.grid(alpha=0.3)

    if "bpfi" in meta and cond == "inner_race":
        ax2.axvline(meta["bpfi"], color="green", linestyle="--", alpha=0.7, label=f"BPFI={meta['bpfi']:.1f}Hz")
        ax2.legend(fontsize=8)
    elif "bpfo" in meta and cond == "outer_race":
        ax2.axvline(meta["bpfo"], color="green", linestyle="--", alpha=0.7, label=f"BPFO={meta['bpfo']:.1f}Hz")
        ax2.legend(fontsize=8)
    elif "bsf" in meta and cond == "ball":
        ax2.axvline(meta["bsf"], color="green", linestyle="--", alpha=0.7, label=f"BSF={meta['bsf']:.1f}Hz")
        ax2.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out_name = f"signal_comparison_{data_dir}.png"
plt.savefig(out_name, dpi=130)
print(f"Saved {out_name}")
