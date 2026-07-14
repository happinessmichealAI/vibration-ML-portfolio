"""
absorber_tuning.py
============================================================
MODULE: Dynamic Absorber (Tuned Mass Damper) Optimization
============================================================
Real problem: adding a secondary mass-spring-damper (like Taipei 101's
tuned mass damper) to cancel vibration in a primary structure at a specific
excitation frequency. The classic design challenge is choosing the
absorber's mass ratio and tuning frequency to minimize the PRIMARY mass's
vibration amplitude. This module uses a genetic algorithm (an AI
optimization technique, as opposed to a supervised classifier/regressor
like the other modules) to automatically find the best absorber tuning --
demonstrating "optimization algorithms tune isolator/absorber design
parameters far faster than manual trial-and-error."

Physics: 2-DOF primary + absorber system, primary mass response amplitude
under steady harmonic excitation F0*sin(wt) on the primary mass M1, using
the standard Den Hartog closed-form transfer function for a damped absorber.
This is the same class of N-DOF forced-vibration problem referenced in the
notes (natural frequencies/mode shapes from the simultaneous equations of
motion of the coupled system).
"""

import numpy as np
import matplotlib.pyplot as plt

def primary_amplitude(w, M1, K1, M2, K2, C2, F0=1.0):
    """Steady-state amplitude of the PRIMARY mass with a damped absorber
    attached (2-DOF system), using the standard closed-form transfer
    function (Den Hartog)."""
    jw = 1j * w
    num = (K2 - M2*w**2) + C2*jw
    den = ((K1 - M1*w**2)*(K2 - M2*w**2) - M2*w**2*K2) + jw*C2*(K1 - M1*w**2 - M2*w**2)
    X1 = F0 * num / den
    return np.abs(X1)

def evaluate_design(mass_ratio, freq_ratio, zeta2, M1, K1, w_sweep):
    """Given a candidate absorber design (as ratios, the standard way
    absorbers are specified), compute peak primary amplitude across a
    frequency sweep -- this is what we want to MINIMIZE."""
    M2 = mass_ratio * M1
    wn1 = np.sqrt(K1 / M1)
    wn2 = freq_ratio * wn1
    K2 = M2 * wn2**2
    C2 = zeta2 * 2 * np.sqrt(K2 * M2)

    amps = primary_amplitude(w_sweep, M1, K1, M2, K2, C2)
    peak_amp = np.max(amps)
    return peak_amp, amps

def genetic_algorithm_optimize(M1, K1, pop_size=40, generations=30, seed=42):
    """Simple genetic algorithm searching (mass_ratio, freq_ratio, zeta2)
    to minimize peak primary vibration amplitude near resonance --
    demonstrates AI-driven design optimization replacing manual
    trial-and-error tuning."""
    rng = np.random.default_rng(seed)
    wn1 = np.sqrt(K1 / M1)
    w_sweep = np.linspace(0.5*wn1, 1.5*wn1, 300)

    bounds = np.array([[0.02, 0.25], [0.7, 1.3], [0.01, 0.3]])

    def random_pop(n):
        return rng.uniform(bounds[:,0], bounds[:,1], size=(n, 3))

    def fitness(pop):
        return np.array([
            evaluate_design(ind[0], ind[1], ind[2], M1, K1, w_sweep)[0]
            for ind in pop
        ])

    pop = random_pop(pop_size)
    history = []

    for gen in range(generations):
        fit = fitness(pop)
        history.append(fit.min())
        order = np.argsort(fit)
        survivors = pop[order[:pop_size//2]]
        children = []
        for _ in range(pop_size - len(survivors)):
            p1, p2 = survivors[rng.integers(len(survivors))], survivors[rng.integers(len(survivors))]
            child = (p1 + p2) / 2
            mutation = rng.normal(0, 0.03, size=3) * (bounds[:,1]-bounds[:,0])
            child = np.clip(child + mutation, bounds[:,0], bounds[:,1])
            children.append(child)
        pop = np.vstack([survivors, children])

    fit = fitness(pop)
    best = pop[np.argmin(fit)]
    best_peak, best_curve = evaluate_design(best[0], best[1], best[2], M1, K1, w_sweep)
    return best, best_peak, history, w_sweep

def build_and_evaluate():
    M1, K1 = 5000.0, 8e6   # primary structure: 5000 kg, stiff mount
    wn1 = np.sqrt(K1/M1)

    print(f"Primary structure natural frequency: {wn1/(2*np.pi):.2f} Hz")

    w_sweep = np.linspace(0.5*wn1, 1.5*wn1, 300)
    baseline_amp, baseline_curve = evaluate_design(1e-6, 1.0, 0.3, M1, K1, w_sweep)
    print(f"Baseline peak amplitude (no absorber): {baseline_amp:.6f}")

    best, best_peak, history, w_sweep = genetic_algorithm_optimize(M1, K1)
    print(f"\nGA-optimized absorber design:")
    print(f"  mass ratio (M2/M1):   {best[0]:.4f}")
    print(f"  freq ratio (wn2/wn1): {best[1]:.4f}")
    print(f"  damping ratio (zeta2):{best[2]:.4f}")
    print(f"  Optimized peak amplitude: {best_peak:.6f}")
    print(f"  Reduction vs baseline: {(1 - best_peak/baseline_amp)*100:.1f}%")

    _, best_curve = evaluate_design(best[0], best[1], best[2], M1, K1, w_sweep)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(w_sweep/(2*np.pi), baseline_curve, label="No absorber", color="#e8615d")
    ax.plot(w_sweep/(2*np.pi), best_curve, label="GA-optimized absorber", color="#5fc37a")
    ax.axvline(wn1/(2*np.pi), color="gray", linestyle="--", alpha=0.5, label="primary resonance")
    ax.set_xlabel("Excitation frequency (Hz)")
    ax.set_ylabel("Primary mass amplitude")
    ax.set_title("Effect of tuned absorber on primary structure response")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.plot(range(1, len(history)+1), history, color="#5b9dd9", marker="o", markersize=3)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best peak amplitude found")
    ax2.set_title("Genetic algorithm convergence")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/absorber_tuning_results.png", dpi=130)
    print("\nSaved results/absorber_tuning_results.png")
    return best, best_peak

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    build_and_evaluate()
