"""Engraving experiment — does total integral predict equilibrium?

Tests current Hebbian rule (dw = lr*s*x - decay*w) с controlled inputs:
- Pulse:      amplitude=1.0 × 100 ticks   (integral = 100)
- Continuous: amplitude=0.1 × 1000 ticks  (integral = 100)
- Burst:      amplitude=2.0 × 50 ticks    (integral = 100)
- Always-on:  amplitude=0.05 × 2000 ticks (integral = 100)

Все имеют **same total input integral**. Если current Hebbian linear-pro-
portional к (amplitude × time), они должны достичь similar equilibrium.

Также shows time-to-equilibrium для каждого pattern — проверяет user's
intuition «strong faster, weak slower».

Все на single channel (channel 0) с zero state perturbation для чистого
single-variable analysis.

Usage:
    python engraving_test.py
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    DIM_INTERNAL, N_INPUT_CHANNELS, HEBBIAN_LR, HEBBIAN_DECAY,
    MultiChannelResonator,
)


def run_engraving(amplitude: float, n_ticks: int, label: str,
                  active_until: int = None, seed: int = 42):
    """Run engraving experiment с controlled signal pattern.

    amplitude: signal value when active
    n_ticks: total ticks
    active_until: tick after which signal turns off (default n_ticks — always on)
    Returns: (column_norm_history shape (n_ticks,), label, total_integral)
    """
    if active_until is None:
        active_until = n_ticks
    np.random.seed(seed)
    r = MultiChannelResonator(seed=seed)

    # Force consistent oscillator state — all phases at 0 → state ≈ 1 везде
    # Это убирает variability от phase dynamics, чистая Hebbian dynamics
    for osc in r.oscillators:
        osc.phase = 0.0

    history = []
    integral = 0.0
    for tick in range(n_ticks):
        signal = amplitude if tick < active_until else 0.0
        integral += abs(signal)

        inp = np.zeros(N_INPUT_CHANNELS)
        inp[0] = signal

        # Reset phases чтобы state остался ~1 — pure Hebbian
        for osc in r.oscillators:
            osc.phase = 0.0

        r.hebbian_update(inp)
        # Track column 0 L2 norm
        history.append(float(np.linalg.norm(r.W_in[:, 0])))

    return np.array(history), label, integral


def plot_curves(experiments, save_path: str):
    """Plot W_in column 0 norm over ticks для каждого experiment."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for hist, label, integral in experiments:
        ax1.plot(hist, label=f"{label} (integral={integral:.1f})", lw=1.5)

    ax1.set_xlabel('tick')
    ax1.set_ylabel('||W_in[:, channel 0]||')
    ax1.set_title('Engraving curve — W_in column norm over time\n(equal total input integral)')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(alpha=0.3)

    # Equilibrium comparison bar chart
    finals = [(label, hist[-1], integral) for hist, label, integral in experiments]
    labels = [f"{l}\n(int={i:.0f})" for l, _, i in finals]
    values = [f for _, f, _ in finals]
    colors = ['#4f46e5', '#10b981', '#f59e0b', '#ec4899']
    ax2.bar(range(len(values)), values, color=colors[:len(values)])
    ax2.set_xticks(range(len(values)))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel('final ||W_in[:, channel 0]||')
    ax2.set_title('Final engraving — equilibrium achieved')
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('Engraving test — same input integral, different distributions',
                 fontsize=13, weight='bold')
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"Saved: {save_path}")


def main():
    print("Running engraving experiments (each имеет same total integral)...")
    print(f"  HEBBIAN_LR = {HEBBIAN_LR}, HEBBIAN_DECAY = {HEBBIAN_DECAY}")
    print()

    # 4 scenarios — все имеют integral=100, distributed differently
    experiments = [
        run_engraving(amplitude=2.0, n_ticks=2000, active_until=50,
                      label='strong burst (A=2.0 × 50 ticks)'),
        run_engraving(amplitude=1.0, n_ticks=2000, active_until=100,
                      label='medium pulse (A=1.0 × 100 ticks)'),
        run_engraving(amplitude=0.1, n_ticks=2000, active_until=1000,
                      label='weak continuous (A=0.1 × 1000 ticks)'),
        run_engraving(amplitude=0.05, n_ticks=2000, active_until=2000,
                      label='very weak persistent (A=0.05 × 2000 ticks)'),
    ]

    # Print equilibrium values + time to half-equilibrium
    print(f"{'Label':<40} {'integral':>10} {'final_w':>10} {'peak':>10} {'t_to_50%':>12}")
    print('-' * 84)
    for hist, label, integral in experiments:
        final = hist[-1]
        peak = hist.max()
        # Find tick where weight reached 50% of peak
        half = peak * 0.5
        idx = np.argmax(hist >= half)
        t_to_half = idx if hist[idx] >= half else 'never'
        print(f"{label:<40} {integral:>10.1f} {final:>10.3f} {peak:>10.3f} {str(t_to_half):>12}")

    plot_curves(experiments, 'engraving_test.png')

    print("\n=== Interpretation ===")
    print("Equal integral but different distribution patterns.")
    print("If Hebbian truly amplitude × time linear — final weights одинаковы.")
    print("If saturation/non-linearity — strong бы saturated, weak achieved more.")
    print()
    print("Time to half-equilibrium показывает 'speed' user'a интуиция:")
    print("- Strong: reaches peak быстро, потом decay'ает к long-term equilibrium")
    print("- Weak: medlenno поднимается к equilibrium, не decay'ает")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
