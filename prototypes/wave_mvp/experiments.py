"""experiments.py — controlled experiments verifying spec findings.

3 subcommands:
- engraving  : Hebbian dynamics — 4 patterns same total integral
- learning   : 1500-tick weak persistent vs strong rare comparison
- scenarios  : coherent / conflict / chaos session comparison

Each generates PNG plot + console summary. Reproducible: change params
в коде или CLI flags, re-run для validate findings в wave-overlay-spec.md
§ «Prototype findings».

Usage:
    python experiments.py engraving
    python experiments.py learning --ticks 1500
    python experiments.py scenarios --ticks 200
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    DIM_INTERNAL, DT, N_INPUT_CHANNELS,
    HEBBIAN_LR_PER_SEC, HEBBIAN_DECAY_PER_SEC,
    AudioAdapter, HRVAdapter, MultiChannelResonator, ResonatorMemory,
    TextAdapter, UniversalEncoder, WaveGenerator,
)


# ════════════════════════════════════════════════════════════════════════════
# 1. Engraving experiment — does total integral predict equilibrium?
# ════════════════════════════════════════════════════════════════════════════

def _engrave_run(amplitude, n_ticks, active_until, seed=42):
    """Run engraving с controlled signal на channel 0. Phase forced к 0
    для clean single-variable analysis."""
    np.random.seed(seed)
    r = MultiChannelResonator(seed=seed)
    history = []
    integral = 0.0
    for tick in range(n_ticks):
        signal = amplitude if tick < active_until else 0.0
        integral += abs(signal)
        inp = np.zeros(N_INPUT_CHANNELS)
        inp[0] = signal
        for osc in r.oscillators:
            osc.phase = 0.0
        r.hebbian_update(inp)
        history.append(float(np.linalg.norm(r.W_in[:, 0])))
    return np.array(history), integral


def cmd_engraving(args):
    """4 patterns same total integral 100 — different distributions."""
    print(f"Engraving experiment (HEBBIAN_LR_PER_SEC={HEBBIAN_LR_PER_SEC}, "
          f"HEBBIAN_DECAY_PER_SEC={HEBBIAN_DECAY_PER_SEC})")
    patterns = [
        ('strong burst (A=2.0 × 50)', 2.0, 2000, 50),
        ('medium pulse (A=1.0 × 100)', 1.0, 2000, 100),
        ('weak continuous (A=0.1 × 1000)', 0.1, 2000, 1000),
        ('very weak persistent (A=0.05 × 2000)', 0.05, 2000, 2000),
    ]
    results = []
    for label, amp, ticks, until in patterns:
        hist, integral = _engrave_run(amp, ticks, until)
        results.append((label, hist, integral))

    print(f"\n{'pattern':<40} {'integral':>10} {'final_w':>10} {'peak':>10}")
    print('-' * 75)
    for label, hist, integral in results:
        print(f"{label:<40} {integral:>10.1f} {hist[-1]:>10.3f} {hist.max():>10.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for label, hist, integral in results:
        ax1.plot(hist, label=f"{label} (int={integral:.0f})", lw=1.5)
    ax1.set_xlabel('tick')
    ax1.set_ylabel('||W_in[:, ch 0]||')
    ax1.set_title('Engraving curve — same total integral, different distributions')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    finals = [(l, h[-1]) for l, h, _ in results]
    colors = ['#4f46e5', '#10b981', '#f59e0b', '#ec4899']
    ax2.bar(range(len(finals)), [v for _, v in finals], color=colors)
    ax2.set_xticks(range(len(finals)))
    ax2.set_xticklabels([l.split('(')[0].strip() for l, _ in finals], fontsize=9, rotation=15)
    ax2.set_ylabel('final ||W_in[:, ch 0]||')
    ax2.set_title('Final equilibrium')
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('Engraving — same input integral, different distributions',
                 fontsize=12, weight='bold')
    fig.savefig(args.out, dpi=120, bbox_inches='tight')
    print(f"\nSaved: {args.out}")


# ════════════════════════════════════════════════════════════════════════════
# 2. Learning dynamics — weak persistent vs strong rare (1500 ticks)
# ════════════════════════════════════════════════════════════════════════════

def _weak_persistent(tick):
    """Stable HRV + audio + rare text каждые 30 ticks."""
    return {
        'text': "stable focus" if tick % 30 == 0 else None,
        'audio': np.ones(50) * 0.05 + np.random.randn(50) * 0.01,
        'hrv': 0.5 + 0.02 * np.random.randn(),
    }


def _strong_rare(tick):
    """Burst каждые 50 ticks, тихо между."""
    spike = (tick % 50 == 0)
    return {
        'text': "URGENT IMPORTANT INTENSE" if spike else None,
        'audio': (np.random.randn(50) * 2.0 + 3.0) if spike else np.random.randn(50) * 0.02,
        'hrv': 0.05 if spike else 0.5 + 0.01 * np.random.randn(),
    }


def _learning_run(input_fn, n_ticks, label, snapshot_every=50, seed=42):
    encoder = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    resonator = MultiChannelResonator(n_input_channels=encoder.total_channels, seed=seed)
    snapshots, snapshot_ticks, phase_var = [], [], []

    for tick in range(n_ticks):
        modality = input_fn(tick)
        channels = encoder.encode(**modality)
        resonator.step(channels, dt=DT)
        resonator.hebbian_update(channels)
        phase_var.append(resonator.phase_variance())
        if tick % snapshot_every == 0:
            snapshots.append(np.linalg.norm(resonator.W_in, axis=0).copy())
            snapshot_ticks.append(tick)

    return {
        'label': label,
        'snapshots': np.array(snapshots),
        'snapshot_ticks': np.array(snapshot_ticks),
        'phase_variance': np.array(phase_var),
        'final_w_in': resonator.W_in.copy(),
    }


def cmd_learning(args):
    """Long Hebbian dynamics — 1500 ticks scenarios."""
    print(f"Learning experiment ({args.ticks} ticks each)...")
    results = [
        _learning_run(_weak_persistent, args.ticks, 'weak persistent'),
        _learning_run(_strong_rare, args.ticks, 'strong rare'),
    ]

    print(f"\n{'scenario':<25} {'text':>8} {'audio':>8} {'hrv':>8}")
    print('-' * 55)
    for r in results:
        f = r['final_w_in']
        text = np.linalg.norm(f[:, :8], axis=0).mean()
        audio = np.linalg.norm(f[:, 8:16], axis=0).mean()
        hrv = np.linalg.norm(f[:, 16:24], axis=0).mean()
        print(f"{r['label']:<25} {text:>8.3f} {audio:>8.3f} {hrv:>8.3f}")

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, hspace=0.4)
    groups = [('text', 0, 8, '#4f46e5'), ('audio', 8, 16, '#10b981'),
              ('hrv', 16, 24, '#f59e0b')]
    for col, r in enumerate(results):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(r['phase_variance'], color='#6366f1', lw=0.8)
        ax.set_title(f'Phase variance — {r["label"]}')
        ax.set_xlabel('tick'); ax.set_ylabel('phase variance')
        ax.set_ylim(0, 1); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[1, col])
        for name, s, e, c in groups:
            ax.plot(r['snapshot_ticks'], r['snapshots'][:, s:e].mean(axis=1),
                    label=name, color=c, lw=1.5)
        ax.set_title('W_in column norms (avg per modality)')
        ax.set_xlabel('tick'); ax.set_ylabel('||W_in[:, ch]||')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[2, col])
        im = ax.imshow(r['final_w_in'], aspect='auto', cmap='RdBu_r',
                       vmin=-0.3, vmax=0.3)
        for x in [8, 16]:
            ax.axvline(x - 0.5, color='black', lw=0.5, alpha=0.4)
        ax.set_title('Final W_in')
        ax.set_xlabel('input channel'); ax.set_ylabel('oscillator')
        plt.colorbar(im, ax=ax, fraction=0.04)

    fig.suptitle(f'Learning dynamics — {args.ticks} ticks Hebbian',
                 fontsize=13, weight='bold')
    fig.savefig(args.out, dpi=120, bbox_inches='tight')
    print(f"\nSaved: {args.out}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Scenarios comparison — coherent / conflict / chaos
# ════════════════════════════════════════════════════════════════════════════

CALM_TEXTS = ["calm relaxed peaceful", "feeling settled grounded",
              "soft mindful awareness", "tranquil restful"]
EXCITED_TEXTS = ["excited engaged active", "vibrant energetic alert",
                 "alive sharp focused", "intense purposeful"]
ANXIOUS_TEXTS = ["anxious worried tense", "stressed pressure pounding",
                 "racing thoughts overwhelmed"]


def _coherent_input(tick):
    text = EXCITED_TEXTS[(tick // 3) % len(EXCITED_TEXTS)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.1 + 1.5,
            'hrv': float(0.75 + 0.02 * np.random.randn())}


def _conflict_input(tick):
    text = CALM_TEXTS[(tick // 3) % len(CALM_TEXTS)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.8 + 1.5,
            'hrv': float(0.15 + 0.05 * np.random.randn())}


def _chaos_input(tick):
    pool = CALM_TEXTS + EXCITED_TEXTS + ANXIOUS_TEXTS
    text = pool[(tick * 7 + 13) % len(pool)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.5 + (1.0 + np.sin(tick * 0.3)),
            'hrv': float(0.5 + 0.4 * np.sin(tick * 0.4))}


def _scenario_run(input_fn, n_ticks, label, seed=42):
    encoder = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    resonator = MultiChannelResonator(n_input_channels=encoder.total_channels, seed=seed)
    phase_var, state_norms = [], []
    for tick in range(n_ticks):
        channels = encoder.encode(**input_fn(tick))
        resonator.step(channels, dt=DT)
        if tick % 5 == 0:
            resonator.hebbian_update(channels)
        phase_var.append(resonator.phase_variance())
        state_norms.append(float(np.linalg.norm(resonator.state())))
    final_phases = np.array([osc.phase for osc in resonator.oscillators])
    return {'label': label, 'phase_variance': np.array(phase_var),
            'state_norm': np.array(state_norms),
            'final_phases': final_phases, 'W_in': resonator.W_in.copy()}


def cmd_scenarios(args):
    """3-way comparison: coherent vs conflict vs chaos."""
    print(f"Scenarios experiment ({args.ticks} ticks each)...")
    scenarios = [('coherent', _coherent_input), ('conflict', _conflict_input),
                 ('chaos', _chaos_input)]
    results = [_scenario_run(fn, args.ticks, label) for label, fn in scenarios]

    print(f"\n{'scenario':<12} {'final phase_var':>16} {'mean':>10}")
    print('-' * 45)
    for r in results:
        v = r['phase_variance']
        print(f"{r['label']:<12} {v[-1]:>16.3f} {v.mean():>10.3f}")

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)
    colors = ['#10b981', '#ef4444', '#f59e0b']
    for col, (r, color) in enumerate(zip(results, colors)):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(r['phase_variance'], color=color, lw=1.0)
        ax.axhline(0.7, color='#ef4444', ls='--', lw=0.6, alpha=0.5)
        ax.set_title(f'{r["label"]} — phase var')
        ax.set_xlabel('tick'); ax.set_ylabel('phase variance')
        ax.set_ylim(0, 1); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[1, col], projection='polar')
        phases = r['final_phases']
        complex_sum = np.exp(1j * phases).mean()
        coherence = np.abs(complex_sum)
        mean_phase = np.angle(complex_sum)
        ax.scatter(phases, np.ones_like(phases), c=color, s=15, alpha=0.6)
        ax.plot([0, mean_phase], [0, coherence], color='#ef4444', lw=2,
                label=f'R={coherence:.2f}')
        ax.set_ylim(0, 1.1); ax.set_yticks([])
        ax.set_title(f'{r["label"]} — phase distribution')
        ax.legend(loc='lower right', fontsize=8)

    fig.suptitle('Scenarios — coherent / conflict / chaos', fontsize=13, weight='bold')
    fig.savefig(args.out, dpi=120, bbox_inches='tight')
    print(f"\nSaved: {args.out}")


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Wave overlay controlled experiments — verify spec findings'
    )
    sub = parser.add_subparsers(dest='cmd', required=True, help='experiment')

    eng = sub.add_parser('engraving',
                         help='4 patterns same total integral — «канавки» dynamics')
    eng.add_argument('--out', default='engraving.png')

    learn = sub.add_parser('learning',
                           help='1500-tick weak persistent vs strong rare')
    learn.add_argument('--ticks', type=int, default=1500)
    learn.add_argument('--out', default='learning.png')

    scen = sub.add_parser('scenarios',
                          help='coherent / conflict / chaos comparison')
    scen.add_argument('--ticks', type=int, default=200)
    scen.add_argument('--out', default='scenarios.png')

    args = parser.parse_args()
    {'engraving': cmd_engraving,
     'learning': cmd_learning,
     'scenarios': cmd_scenarios}[args.cmd](args)


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
