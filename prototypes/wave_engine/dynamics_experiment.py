"""dynamics_test.py — diagnostic для loop closure behavior.

Inject controlled initial state, run silent input, observe:
- Coherence trajectory R(t)
- Distinctness D(t)
- Emission timing per kind
- Feedback channel activity windows
- W_in accumulation
- Phase distribution evolution

Diagnostic outcomes:
    Echo dies < 50 ticks      → underdamped, нужен active sustain mechanism
    Echo sustains stable      → loop closure functional, ready для intrinsic freq
    Echo amplifies            → instability, нужен damping (homeostasis)
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
import numpy as np
import matplotlib.pyplot as plt

from src.wave_engine.resonator import RelationalResonator, TimeWaves
from src.wave_engine.generator import WaveGenerator


N_UNITS = 64
N_INPUT_CHANNELS = 24
N_TIME_CHANNELS = 3
N_FEEDBACK_CHANNELS = 6
N_CHANNELS = N_INPUT_CHANNELS + N_TIME_CHANNELS + N_FEEDBACK_CHANNELS  # 33
FEEDBACK_DURATION_TICKS = 50


def run_dynamics(initial_setup_fn, n_ticks: int = 300, seed: int = 42):
    """Run silent-input dynamics с injected initial state."""
    np.random.seed(seed)
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=seed)
    g = WaveGenerator(r, history_window=200, cooldown_ticks=5)
    tw = TimeWaves(sync_to_now=False)

    initial_setup_fn(r)
    last_emission = None

    history = {
        'R': [], 'D': [],
        'tick_emissions': [],
        'feedback_active': [],
        'W_in_norm': [],
        'phase_snapshots': [],
    }

    for tick in range(n_ticks):
        # Silent input + time waves + feedback echo
        input_phases = np.zeros(N_INPUT_CHANNELS)
        tw.step(1.0)
        time_phases = tw.phases()

        if last_emission is not None and tick - last_emission.tick < FEEDBACK_DURATION_TICKS:
            feedback = last_emission.phases[:N_FEEDBACK_CHANNELS]
            history['feedback_active'].append(True)
        else:
            feedback = np.zeros(N_FEEDBACK_CHANNELS)
            history['feedback_active'].append(False)

        ch_phases = np.concatenate([input_phases, time_phases, feedback])
        r.step(ch_phases)

        history['R'].append(r.coherence())
        history['D'].append(r.distinctness())
        history['W_in_norm'].append(float(np.linalg.norm(r.W_in)))

        if tick % 30 == 0:
            history['phase_snapshots'].append((tick, r.phases.copy()))

        event = g.observe()
        if event is not None:
            last_emission = event
            history['tick_emissions'].append((tick, event.kind, event.note))

    return history


# ── Initial state setups ─────────────────────────────────────────────────

def setup_aligned(r):
    """All phases concentrated near 0 — initial high coherence."""
    r.phases = np.random.uniform(-0.1, 0.1, r.n_units) % (2 * np.pi)


def setup_scattered(r):
    """Uniform random phases — initial low coherence."""
    r.phases = np.random.uniform(0, 2 * np.pi, r.n_units)


def setup_bimodal(r):
    """Half phases near 0, half near π — bifurcation initial state."""
    r.phases = np.where(
        np.random.uniform(0, 1, r.n_units) < 0.5,
        np.random.uniform(-0.1, 0.1, r.n_units),
        np.random.uniform(np.pi - 0.1, np.pi + 0.1, r.n_units),
    ) % (2 * np.pi)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("Loop closure dynamics test")
    print(f"N_UNITS={N_UNITS}, N_CHANNELS={N_CHANNELS}")
    print(f"FEEDBACK_DURATION={FEEDBACK_DURATION_TICKS} ticks\n")

    n_ticks = 300
    scenarios = [
        ('aligned', setup_aligned),
        ('scattered', setup_scattered),
        ('bimodal', setup_bimodal),
    ]

    runs = {}
    for label, setup in scenarios:
        h = run_dynamics(setup, n_ticks=n_ticks)
        runs[label] = h
        print(f"=== {label} ===")
        print(f"  R initial: {h['R'][0]:.3f}")
        print(f"  R @ tick 50:  {h['R'][50]:.3f}")
        print(f"  R @ tick 150: {h['R'][150]:.3f}")
        print(f"  R final:      {h['R'][-1]:.3f}")
        print(f"  Emissions: {len(h['tick_emissions'])}")
        if h['tick_emissions']:
            kinds = [k for _, k, _ in h['tick_emissions']]
            from collections import Counter
            kind_counts = Counter(kinds)
            for k, n in kind_counts.items():
                print(f"    {k}: {n}")
        feedback_ratio = sum(h['feedback_active']) / n_ticks
        print(f"  Feedback active ratio: {feedback_ratio:.2f}")
        print(f"  ||W_in||: {h['W_in_norm'][0]:.2f} → {h['W_in_norm'][-1]:.2f}")
        print()

    # Diagnostic interpretation
    print("=== Diagnostic ===")
    for label, h in runs.items():
        r_final_window = np.mean(h['R'][-20:])
        r_initial_window = np.mean(h['R'][:20])
        delta = r_final_window - r_initial_window
        n_emissions = len(h['tick_emissions'])

        if abs(delta) < 0.05 and n_emissions > 5:
            verdict = 'STABLE — echo sustains, loop closure functional'
        elif delta > 0.1:
            verdict = 'AMPLIFY — instability'
        elif delta < -0.1:
            verdict = 'DECAY — echo dies'
        elif n_emissions == 0:
            verdict = 'INERT — no emissions, system frozen'
        else:
            verdict = 'MIXED'
        print(f"  {label}: ΔR={delta:+.3f}, emissions={n_emissions} → {verdict}")

    # Plot
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 3, hspace=0.5, wspace=0.3)

    colors = {'aligned': '#10b981', 'scattered': '#ef4444', 'bimodal': '#7c3aed'}
    kind_markers = {'focus': 'o', 'recall': 's', 'dissonance': '^'}

    # Row 1: R + D trajectories
    for col, (label, h) in enumerate(runs.items()):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(h['R'], color=colors[label], lw=1.0, label='R')
        ax.plot(h['D'], color='gray', lw=0.6, alpha=0.7, label='D')
        # Emission markers
        for tick, kind, _ in h['tick_emissions']:
            ax.scatter(tick, h['R'][tick],
                       marker=kind_markers[kind], s=50, alpha=0.7,
                       color=colors[label], edgecolors='black', linewidths=0.5)
        # Shade feedback active windows
        for i, active in enumerate(h['feedback_active']):
            if active:
                ax.axvspan(i, i + 1, alpha=0.05, color=colors[label])
        ax.set_title(f'{label}', fontsize=10)
        ax.set_xlabel('tick')
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(alpha=0.3)

    # Row 2: ||W_in|| accumulation
    ax = fig.add_subplot(gs[1, :])
    for label, h in runs.items():
        ax.plot(h['W_in_norm'], color=colors[label], lw=1.2, label=label)
    ax.set_title('||W_in|| accumulation — Hebbian learning during silent input')
    ax.set_xlabel('tick')
    ax.set_ylabel('||W_in||')
    ax.legend()
    ax.grid(alpha=0.3)

    # Row 3: phase evolution polar (snapshots over time)
    for col, (label, h) in enumerate(runs.items()):
        ax = fig.add_subplot(gs[2, col], projection='polar')
        snapshots = h['phase_snapshots']
        for i, (tick, phases) in enumerate(snapshots):
            alpha = 0.15 + 0.85 * i / max(1, len(snapshots) - 1)
            ax.scatter(phases, np.ones_like(phases) * (0.4 + 0.06 * i),
                       color=colors[label], alpha=alpha, s=12)
        ax.set_yticks([])
        ax.set_title(f'{label} phase evolution\n(faded → solid over time)',
                     fontsize=9, pad=15)

    fig.suptitle('Loop closure dynamics — silent input + emission feedback',
                 fontsize=13, weight='bold')
    fig.savefig('dynamics.png', dpi=120, bbox_inches='tight')
    print("\nSaved: dynamics.png")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
