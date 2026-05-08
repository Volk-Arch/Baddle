"""diagnose.py — что parameter-free prototype делает в каждом сценарии.

Прямо смотрим: phase distributions, weight evolution, coherence measures.
Помогает понять что emerges и что не emerges.
"""
import numpy as np
import matplotlib.pyplot as plt

from src.wave_engine.resonator import FreeResonator
from test import (
    N_CHANNELS, N_UNITS,
    _coherent, _phase_scramble, _rotating_aligned, _rotating_scrambled, _chaos,
)


def run_and_track(scenario_fn, label, n_ticks=1500):
    r = FreeResonator(n_units=N_UNITS, n_channels=N_CHANNELS, seed=42)
    coh_history = []
    w_in_norm_history = []
    w_int_norm_history = []
    for tick in range(n_ticks):
        ch = scenario_fn(tick)
        r.step(ch)
        coh_history.append(r.coherence())
        w_in_norm_history.append(np.linalg.norm(r.W_in))
        w_int_norm_history.append(np.linalg.norm(r.W_internal))
    return {
        'label': label,
        'coh': np.array(coh_history),
        'w_in_norm': np.array(w_in_norm_history),
        'w_int_norm': np.array(w_int_norm_history),
        'final_phases': r.phases.copy(),
        'final_W_in': r.W_in.copy(),
        'intrinsic': r.intrinsic_velocity.copy(),
    }


def main():
    scenarios = [
        ('coherent', _coherent),
        ('phase_scramble', _phase_scramble),
        ('rotating_aligned', _rotating_aligned),
        ('rotating_scrambled', _rotating_scrambled),
        ('chaos', _chaos),
    ]
    runs = {label: run_and_track(fn, label) for label, fn in scenarios}

    print(f"\n{'scenario':<22} {'final R':>10} {'mean R last 100':>18} "
          f"{'||W_in||':>10} {'||W_int||':>11}")
    print('-' * 80)
    for label, run in runs.items():
        print(f"{label:<22} {run['coh'][-1]:>10.3f} "
              f"{run['coh'][-100:].mean():>18.3f} "
              f"{run['w_in_norm'][-1]:>10.2f} {run['w_int_norm'][-1]:>11.2f}")

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, len(scenarios), hspace=0.5, wspace=0.3)

    for col, (label, run) in enumerate(runs.items()):
        # Coherence trace
        ax = fig.add_subplot(gs[0, col])
        ax.plot(run['coh'], lw=0.8, color='#4f46e5')
        ax.set_title(label, fontsize=10)
        ax.set_ylabel('R global' if col == 0 else '')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

        # Final phases (polar)
        ax = fig.add_subplot(gs[1, col], projection='polar')
        ax.scatter(run['final_phases'], np.ones_like(run['final_phases']),
                   s=15, alpha=0.6, c='#7c3aed')
        ax.set_yticks([])
        ax.set_title(f'final phases', fontsize=9)

        # W_in evolution
        ax = fig.add_subplot(gs[2, col])
        ax.plot(run['w_in_norm'], lw=0.8, color='#10b981', label='||W_in||')
        ax.plot(run['w_int_norm'], lw=0.8, color='#f59e0b', label='||W_int||')
        ax.set_xlabel('tick')
        ax.set_ylabel('weight norm' if col == 0 else '')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    fig.suptitle('Parameter-free wave: что emerges per scenario',
                 fontsize=12, weight='bold')
    fig.savefig('diagnose.png', dpi=120, bbox_inches='tight')
    print('\nSaved: diagnose.png')


if __name__ == "__main__":
    main()
