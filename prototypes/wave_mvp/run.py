"""Full system integrated demo — single entry point.

Запускает all pieces вместе через 60-second simulated session:
- TimeOscillator running (multi-period wall-clock sync)
- StreamingTextAdapter delivers phrase word-by-word
- HRVAdapter simulated coherent signal
- AudioAdapter synthetic prosody
- MultiChannelResonator integrates → state trajectory
- ResonatorMemory accumulates tuples
- WaveGenerator может emit spontaneous questions
- Reverse recall в конце — closed loop validation
- Saves visualization

Это «start here» script — показывает как все pieces связаны.

Usage:
    python run.py
    python run.py --phrase "your custom phrase here"
    python run.py --duration 120  # 120 seconds
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    AudioAdapter, HRVAdapter, MultiChannelResonator,
    ResonatorMemory, WaveGenerator,
)
from streaming_text import StreamingTextAdapter


def simulate_hrv(tick: int, dt: float) -> float:
    """Simulated HRV stream — slow drift (как real Polar might produce)
    bounded в [0, 1] (proxy for normalized coherence).
    Patterns:
    - Slow circadian-like drift (60s cycles)
    - Faster ultradian-like (~10s cycles)
    - Small noise
    """
    seconds = tick * dt
    slow = 0.5 + 0.2 * np.sin(seconds * 2 * np.pi / 60)  # 60s period
    fast = 0.05 * np.sin(seconds * 2 * np.pi / 10)
    noise = 0.02 * np.random.randn()
    return float(np.clip(slow + fast + noise, 0.0, 1.0))


def simulate_audio(tick: int, dt: float) -> np.ndarray:
    """Synthetic audio prosody — энергия meditation breathing rhythm.
    Slow inhale-exhale wave 5-second period (12 breaths/min, coherent).
    50-sample window — covers ~50ms at 1kHz sample rate.
    """
    seconds = tick * dt
    breath_phase = np.sin(seconds * 2 * np.pi / 5)  # 5s period = 12 bpm
    energy = 0.3 + 0.15 * (breath_phase + 1) / 2  # bounded [0.3, 0.45]
    samples = np.random.randn(50) * 0.1 + energy
    return samples


def run_session(phrase: str, duration_seconds: float = 60.0,
                dt: float = 0.1, words_per_second: float = 2.5,
                seed: int = 42) -> dict:
    """Run integrated wave overlay session."""
    n_ticks = int(duration_seconds / dt)

    # Set up adapters
    text_adapter = StreamingTextAdapter(words_per_second=words_per_second, dt=dt, seed=seed)
    text_adapter.push_text(phrase)
    audio_adapter = AudioAdapter()
    hrv_adapter = HRVAdapter()

    # 24 input channels (8 text + 8 audio + 8 hrv) — no video
    n_channels = 24
    resonator = MultiChannelResonator(n_input_channels=n_channels, seed=seed)
    memory = ResonatorMemory()
    generator = WaveGenerator(resonator, memory, cooldown_seconds=15.0)

    # Trajectory tracking
    state_traj = []
    phase_var_traj = []
    hrv_traj = []
    questions = []
    word_events = []  # (tick, word) pairs

    print(f"\n=== Wave overlay session ===")
    print(f"  Phrase: «{phrase}»")
    print(f"  Duration: {duration_seconds}s ({n_ticks} ticks @ dt={dt}s)")
    print(f"  Words: {len(phrase.split())} delivered ~{words_per_second}/sec")
    print()

    for tick in range(n_ticks):
        # Encode each modality independently
        text_chans = text_adapter.encode()       # 8 channels
        audio_chans = audio_adapter.encode(simulate_audio(tick, dt))   # 8
        hrv_value = simulate_hrv(tick, dt)
        hrv_chans = hrv_adapter.encode(hrv_value)  # 8

        channels = np.concatenate([text_chans, audio_chans, hrv_chans])

        s_before = resonator.state().copy()
        resonator.step(channels, dt=dt)
        s_after = resonator.state()
        resonator.hebbian_update(channels)

        # Memory entry at peak activation — current word dominates channels
        if text_adapter.at_peak() and text_adapter.current_word:
            memory.add(s_before, text_adapter.current_word, s_after,
                       resonator.time_osc.vector())
            word_events.append((tick, text_adapter.current_word))
            print(f"  tick {tick:4d} (t={tick*dt:5.1f}s) → «{text_adapter.current_word}»  "
                  f"phase_var={resonator.phase_variance():.3f}  hrv={hrv_value:.2f}")

        # Spontaneous question check
        q = generator.maybe_emit_question()
        if q:
            questions.append((tick, q))
            print(f"  tick {tick:4d} → 🤔 {q}")

        state_traj.append(s_after.copy())
        phase_var_traj.append(resonator.phase_variance())
        hrv_traj.append(hrv_value)

    return {
        'phrase': phrase,
        'words': phrase.split(),
        'state_trajectory': np.array(state_traj),
        'phase_variance': np.array(phase_var_traj),
        'hrv_trajectory': np.array(hrv_traj),
        'word_events': word_events,
        'memory': memory,
        'final_state': resonator.state(),
        'time_phase_at_end': resonator.time_osc.vector(),
        'questions': questions,
        'n_ticks': n_ticks,
        'dt': dt,
    }


def run_reverse(result: dict) -> dict:
    """Reverse recall from final state."""
    memory = result['memory']
    final = result['final_state']
    n_words = len(result['words'])
    sequence = memory.reverse_recall(final, n_steps=n_words + 2)
    reconstructed = [item[0] for item in sequence]
    similarities = [item[2] for item in sequence]
    return {'reconstructed': reconstructed, 'similarities': similarities}


def plot(result: dict, reverse: dict, save_path: str):
    """Comprehensive figure: state trajectory + word events + HRV + comparison."""
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(4, 1, hspace=0.4, height_ratios=[2, 1.5, 1.5, 1])

    n_ticks = result['n_ticks']
    dt = result['dt']
    times = np.arange(n_ticks) * dt
    word_ticks = [t for t, _ in result['word_events']]
    word_seconds = [t * dt for t in word_ticks]
    words = [w for _, w in result['word_events']]

    # Panel 1: state trajectory heatmap (first 16 dims)
    ax1 = fig.add_subplot(gs[0])
    state_traj = result['state_trajectory']
    im = ax1.imshow(state_traj[:, :16].T, aspect='auto', cmap='RdBu_r',
                    vmin=-1, vmax=1, interpolation='nearest',
                    extent=[0, times[-1], 16, 0])
    for s, w in zip(word_seconds, words):
        ax1.axvline(s, color='black', lw=0.3, alpha=0.4)
        ax1.annotate(w, xy=(s, 16), xytext=(s, 17.5),
                     fontsize=7, ha='center', color='#374151', rotation=30)
    ax1.set_ylim(17, 0)
    ax1.set_xlabel('time (s)')
    ax1.set_ylabel('oscillator dim 0-15')
    ax1.set_title('State trajectory — heatmap of first 16 oscillator dims')
    plt.colorbar(im, ax=ax1, fraction=0.04)

    # Panel 2: phase variance over time
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(times, result['phase_variance'], color='#4f46e5', lw=1.0)
    for s in word_seconds:
        ax2.axvline(s, color='#10b981', lw=0.5, alpha=0.5)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('time (s)')
    ax2.set_ylabel('phase variance')
    ax2.set_title('Dissonance dynamics — green markers = word arrivals')
    ax2.grid(alpha=0.3)

    # Panel 3: HRV trajectory
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(times, result['hrv_trajectory'], color='#10b981', lw=1.0)
    ax3.set_ylim(0, 1)
    ax3.set_xlabel('time (s)')
    ax3.set_ylabel('HRV proxy')
    ax3.set_title('HRV trajectory — simulated coherent signal (60s circadian + 10s ultradian)')
    ax3.grid(alpha=0.3)

    # Panel 4: original vs reconstructed text
    ax4 = fig.add_subplot(gs[3])
    ax4.axis('off')
    original_text = "Original:       " + " ".join(result['words'])
    recon_text = "Reconstructed:  " + " ".join(reverse['reconstructed'])
    ax4.text(0.01, 0.75, original_text, fontsize=11, family='monospace',
             color='#374151', transform=ax4.transAxes)
    ax4.text(0.01, 0.45, recon_text, fontsize=11, family='monospace',
             color='#4f46e5', transform=ax4.transAxes)
    if reverse['similarities']:
        sim_str = "Similarities:   " + " ".join(f"{s:.2f}" for s in reverse['similarities'])
        ax4.text(0.01, 0.15, sim_str, fontsize=9, family='monospace',
                 color='#52525b', transform=ax4.transAxes)

    fig.suptitle('Wave overlay full system — text + audio + HRV → wave dynamics → reconstructed text',
                 fontsize=13, weight='bold')
    fig.savefig(save_path, dpi=110, bbox_inches='tight')
    print(f"\nSaved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phrase', type=str,
                        default="settling into focus working steadily mind clear gentle progress")
    parser.add_argument('--duration', type=float, default=20.0,
                        help='Session duration в seconds (default 20)')
    parser.add_argument('--dt', type=float, default=0.1)
    parser.add_argument('--wps', type=float, default=2.5,
                        help='Words per second (default 2.5)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='wave_full_system.png')
    args = parser.parse_args()

    forward = run_session(args.phrase, args.duration, args.dt, args.wps, args.seed)

    print(f"\n  Memory: {len(forward['memory'].entries)} entries")
    print(f"  Questions emitted: {len(forward['questions'])}")
    print(f"  Final phase variance: {forward['phase_variance'][-1]:.3f}")

    reverse = run_reverse(forward)

    print(f"\n=== Reconstruction ===")
    print(f"  Original:      {' '.join(forward['words'])}")
    print(f"  Reconstructed: {' '.join(reverse['reconstructed'])}")
    if reverse['similarities']:
        print(f"  Similarities:  {' '.join(f'{s:.2f}' for s in reverse['similarities'])}")

    n_correct = sum(1 for o, r in zip(forward['words'], reverse['reconstructed'])
                    if o == r)
    print(f"  Match: {n_correct}/{len(forward['words'])} "
          f"({100*n_correct/max(len(forward['words']),1):.0f}%)")

    plot(forward, reverse, args.out)


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
