"""Learning demo — weak persistent vs strong rare сигнал.

Показывает «канавки» dynamics через 1500 ticks:
- WEAK persistent: HRV stable ≈ 0.5, audio quiet ≈ 0.05, occasional text
  («stable focus» каждые 30 ticks). Per-tick magnitudes maly но сигнал
  always present → Hebbian gain accumulates.
- STRONG rare: burst раз в 50 ticks (text URGENT, audio 3.0, HRV 0.05).
  Между bursts — silence. Per-tick magnitude огромный но decay between
  bursts erodes Hebbian connections.

Hypothesis: weak persistent eventually engraves stronger column norm
в W_in чем strong rare, потому что Hebbian decay между rare bursts
переmолачивает gain.

Usage:
    python learning_demo.py [--ticks 1500]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    AudioAdapter,
    HRVAdapter,
    MultiChannelResonator,
    ResonatorMemory,
    TextAdapter,
    UniversalEncoder,
    VideoAdapter,
    WaveGenerator,
)
from visualize import weak_persistent_input, strong_rare_input


def run_with_w_in_snapshots(
    n_ticks: int,
    input_fn,
    label: str,
    seed: int = 42,
    snapshot_every: int = 50,
):
    """Run session, capture W_in column norms snapshots каждые N ticks."""
    encoder = UniversalEncoder([
        TextAdapter(),
        AudioAdapter(),
        HRVAdapter(),
        VideoAdapter(),
    ])
    resonator = MultiChannelResonator(
        n_input_channels=encoder.total_channels, seed=seed
    )
    memory = ResonatorMemory()
    generator = WaveGenerator(resonator, memory, cooldown_seconds=10)

    snapshots = []
    snapshot_ticks = []
    phase_vars = []
    spikes = []  # ticks где input был сильный

    for tick in range(n_ticks):
        modality = input_fn(tick)
        if modality.get('text') is not None:
            spikes.append(tick)
        channels = encoder.encode(**modality)

        s_before = resonator.state().copy()
        resonator.step(channels, dt=0.1)
        s_after = resonator.state()

        memory.add(s_before, modality.get('text') or "silent",
                   s_after, resonator.time_osc.vector())
        resonator.hebbian_update(channels)
        phase_vars.append(resonator.phase_variance())

        if tick % snapshot_every == 0:
            # L2 norm каждой column W_in (weight per input channel)
            col_norms = np.linalg.norm(resonator.W_in, axis=0)
            snapshots.append(col_norms.copy())
            snapshot_ticks.append(tick)

    return {
        'label': label,
        'snapshots': np.array(snapshots),  # shape (n_snapshots, 32)
        'snapshot_ticks': np.array(snapshot_ticks),
        'phase_variance': np.array(phase_vars),
        'spike_ticks': spikes,
        'final_w_in': resonator.W_in.copy(),
    }


def plot_learning(results: list[dict], save_path: str):
    """3-row figure:
    row 0: phase_variance over time для каждого scenario
    row 1: column-norm trajectories — каждая channel column над time
    row 2: final W_in heatmap
    """
    fig = plt.figure(figsize=(7 * len(results), 11))
    gs = fig.add_gridspec(3, len(results), hspace=0.3, wspace=0.25)

    # Channel labels — first 8 text, next 8 audio, etc
    channel_groups = [
        ('text', 0, 8, '#4f46e5'),
        ('audio', 8, 16, '#10b981'),
        ('hrv', 16, 24, '#f59e0b'),
        ('video', 24, 32, '#a3a3a3'),
    ]

    for col, result in enumerate(results):
        ax_phase = fig.add_subplot(gs[0, col])
        ax_phase.plot(result['phase_variance'], color='#6366f1', lw=0.8)
        # Mark spike events для strong-rare scenario
        for spike in result['spike_ticks']:
            ax_phase.axvline(spike, color='#ef4444', lw=0.3, alpha=0.3)
        ax_phase.set_title(f'Phase variance — {result["label"]}')
        ax_phase.set_xlabel('tick')
        ax_phase.set_ylabel('phase variance')
        ax_phase.set_ylim(0, 1)
        ax_phase.grid(alpha=0.3)

        # Column norms over time, grouped by modality
        ax_w = fig.add_subplot(gs[1, col])
        snapshots = result['snapshots']  # (n_snapshots, 32)
        ticks = result['snapshot_ticks']
        for name, start, end, color in channel_groups:
            # Average column norms in this modality group
            mod_avg = snapshots[:, start:end].mean(axis=1)
            ax_w.plot(ticks, mod_avg, label=name, color=color, lw=1.5)
        ax_w.set_title(f'W_in column norms (avg per modality)')
        ax_w.set_xlabel('tick')
        ax_w.set_ylabel('||W_in[:, channel]||')
        ax_w.legend(loc='best', fontsize=8)
        ax_w.grid(alpha=0.3)

        # Final W_in heatmap
        ax_h = fig.add_subplot(gs[2, col])
        im = ax_h.imshow(result['final_w_in'], aspect='auto', cmap='RdBu_r',
                         vmin=-0.3, vmax=0.3, interpolation='nearest')
        for x in [8, 16, 24]:
            ax_h.axvline(x - 0.5, color='black', lw=0.5, alpha=0.4)
        ax_h.set_title(f'Final W_in (modality groups)')
        ax_h.set_xlabel('input channel')
        ax_h.set_ylabel('oscillator')
        plt.colorbar(im, ax=ax_h, fraction=0.04)

    fig.suptitle('Wave MVP — Hebbian dynamics: weak persistent vs strong rare',
                 fontsize=13, weight='bold')
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticks', type=int, default=1500)
    parser.add_argument('--out', type=str, default='wave_learning.png')
    args = parser.parse_args()

    print(f"Running weak persistent ({args.ticks} ticks)...")
    weak = run_with_w_in_snapshots(
        args.ticks, weak_persistent_input,
        label='weak persistent (stable HRV+audio+rare text)'
    )
    print(f"Running strong rare ({args.ticks} ticks)...")
    strong = run_with_w_in_snapshots(
        args.ticks, strong_rare_input,
        label='strong rare (burst every 50 ticks)'
    )

    plot_learning([weak, strong], args.out)

    # Print summary
    print("\n=== Final W_in column norms by modality (mean) ===")
    for r in [weak, strong]:
        final = r['final_w_in']
        text_norm = np.linalg.norm(final[:, :8], axis=0).mean()
        audio_norm = np.linalg.norm(final[:, 8:16], axis=0).mean()
        hrv_norm = np.linalg.norm(final[:, 16:24], axis=0).mean()
        video_norm = np.linalg.norm(final[:, 24:32], axis=0).mean()
        print(f"  {r['label']:50}")
        print(f"    text={text_norm:.3f} audio={audio_norm:.3f} "
              f"hrv={hrv_norm:.3f} video={video_norm:.3f}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
