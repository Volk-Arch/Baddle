"""diagnose.py — что resonator делает в coherent vs conflict scenarios.

Без BS: feed scenario, run N ticks, посмотреть oscillator phases прямо
в каждой freq band. Coherent should produce locked phases; conflict — scattered.
"""
import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import DT, MultiChannelResonator
from baseline_comparison import (
    CHANNEL_FREQS_HZ, _coherent_input, _conflict_input,
)


def run_and_inspect(scenario_fn, label, n_ticks=4000, warmup=600):
    """Run scenario, return final phases + per-band coherence trajectories."""
    r = MultiChannelResonator(
        n_input_channels=24, seed=42,
        freq_aligned=True, channel_freqs_hz=CHANNEL_FREQS_HZ,
    )
    osc_freqs = np.array([osc.freq / (2*np.pi) for osc in r.oscillators])

    # Bands and which oscillators are в каждой
    bands = [(0.5, 4, 'delta'), (4, 8, 'theta'),
             (8, 12, 'alpha'), (12, 30, 'beta'), (30, 100, 'gamma')]
    band_masks = {name: (osc_freqs >= lo) & (osc_freqs < hi)
                  for lo, hi, name in bands}

    # Track coherence per band over time
    coh_history = {name: [] for name in band_masks}
    drive_history = []

    for tick in range(n_ticks):
        ch_phases = scenario_fn(tick)
        r.step_phase_coupled(ch_phases, dt=DT)
        for name, mask in band_masks.items():
            if mask.sum() < 2:
                coh_history[name].append(0.0)
                continue
            phases_in_band = np.array(
                [o.phase for o, m in zip(r.oscillators, mask) if m]
            )
            r_param = float(np.abs(np.exp(1j * phases_in_band).mean()))
            coh_history[name].append(r_param)

    # Final phases
    final_phases = np.array([o.phase for o in r.oscillators])
    return {
        'label': label,
        'osc_freqs': osc_freqs,
        'final_phases': final_phases,
        'coh_history': coh_history,
        'band_masks': band_masks,
    }


def main():
    print("Running coherent + conflict diagnostic...")
    coh = run_and_inspect(_coherent_input, 'coherent')
    cnf = run_and_inspect(_conflict_input, 'conflict')

    # Print per-band coherence final values
    print(f"\n{'band':<8} {'#osc':>5} {'coh_R':>8} {'cnf_R':>8} {'diff':>8}")
    print('-' * 45)
    for name in coh['coh_history']:
        n = int(coh['band_masks'][name].sum())
        c_final = np.mean(coh['coh_history'][name][-100:])
        f_final = np.mean(cnf['coh_history'][name][-100:])
        print(f"{name:<8} {n:>5} {c_final:>8.3f} {f_final:>8.3f} "
              f"{c_final - f_final:>+8.3f}")

    # Plots
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)

    # Coherence per band over time (coherent)
    ax = fig.add_subplot(gs[0, 0])
    for name, hist in coh['coh_history'].items():
        ax.plot(hist, label=name, lw=1.0)
    ax.set_title(f'Per-band R — {coh["label"]}')
    ax.set_xlabel('tick'); ax.set_ylabel('R'); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 1])
    for name, hist in cnf['coh_history'].items():
        ax.plot(hist, label=name, lw=1.0)
    ax.set_title(f'Per-band R — {cnf["label"]}')
    ax.set_xlabel('tick'); ax.set_ylabel('R'); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Final phase scatter coh / cnf
    for col, run in enumerate([coh, cnf]):
        ax = fig.add_subplot(gs[1, col], projection='polar')
        # Color by band
        band_colors = {'delta': '#3b82f6', 'theta': '#8b5cf6',
                       'alpha': '#10b981', 'beta': '#f59e0b', 'gamma': '#ef4444'}
        for name, mask in run['band_masks'].items():
            if mask.sum() == 0:
                continue
            phases = run['final_phases'][mask]
            ax.scatter(phases, np.ones_like(phases),
                       c=band_colors[name], s=30, alpha=0.7, label=name)
        ax.set_title(f'Final phases — {run["label"]}')
        ax.set_yticks([])
        if col == 1:
            ax.legend(loc='upper right', fontsize=7, bbox_to_anchor=(1.3, 1.1))

    # Osc freq distribution
    ax = fig.add_subplot(gs[2, 0])
    ax.hist(coh['osc_freqs'], bins=20, color='gray', edgecolor='black')
    ax.set_title('Oscillator natural freq distribution (Hz)')
    ax.set_xlabel('Hz'); ax.set_ylabel('count')
    ax.set_xscale('log'); ax.grid(alpha=0.3)

    # Channel freq distribution
    ax = fig.add_subplot(gs[2, 1])
    ax.scatter(CHANNEL_FREQS_HZ, np.zeros(24), s=30, color='blue')
    ax.set_xscale('log')
    ax.set_xlabel('Hz')
    ax.set_title('Channel frequencies')
    ax.set_yticks([])
    ax.grid(alpha=0.3)

    fig.suptitle('Diagnostic — coherent vs conflict resonator dynamics',
                 fontsize=12, weight='bold')
    fig.savefig('diagnose.png', dpi=110, bbox_inches='tight')
    print("\nSaved: diagnose.png")


if __name__ == "__main__":
    main()
