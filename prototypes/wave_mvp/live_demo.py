"""Live monitoring — visual evidence что текст запомнился.

Запускает session в реальном времени с matplotlib animation:

  Top panel:    Phase variance over time (scrolling line)
  Middle panel: Memory similarity heatmap — rows = remembered words,
                columns = recent ticks. Color = cosine similarity к
                current state. **Bright cells = system «помнит» это
                слово right now** (state resonates с тем moment).
  Bottom panel: Currently dominant memory — top match per tick + score.

Это прямой ответ на «как посмотреть что текст запомнился»:
  - Heatmap shows which past words «активны» в current state
  - Bright bands = memory traces firing
  - Following a phrase forward → следишь как state passes через past
    moments → видны как resonance hits row by row.

Также есть `--no-anim` flag — outputs rich console live trace вместо
matplotlib (для terminal-only).

Usage:
    python live_demo.py
    python live_demo.py --phrase "your phrase here"
    python live_demo.py --duration 30
    python live_demo.py --no-anim       # console-only, no plot
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from wave_overlay_mvp import (
    AudioAdapter, HRVAdapter, MultiChannelResonator, ResonatorMemory,
    WaveGenerator,
)
from streaming_text import StreamingTextAdapter


def simulate_hrv(tick, dt):
    seconds = tick * dt
    return float(np.clip(0.5 + 0.2 * np.sin(seconds * 2 * np.pi / 60)
                          + 0.05 * np.sin(seconds * 2 * np.pi / 10)
                          + 0.02 * np.random.randn(), 0.0, 1.0))


def simulate_audio(tick, dt):
    seconds = tick * dt
    breath = 0.3 + 0.15 * (np.sin(seconds * 2 * np.pi / 5) + 1) / 2
    return np.random.randn(50) * 0.1 + breath


# ── Console live trace ────────────────────────────────────────────────────

def run_console_live(phrase: str, duration: float, dt: float, wps: float,
                     seed: int = 42) -> None:
    """Console-only live monitoring — print rich state per tick."""
    n_ticks = int(duration / dt)
    text_adapter = StreamingTextAdapter(words_per_second=wps, dt=dt, seed=seed)
    text_adapter.push_text(phrase)
    audio_adapter = AudioAdapter()
    hrv_adapter = HRVAdapter()

    resonator = MultiChannelResonator(n_input_channels=24, seed=seed)
    memory = ResonatorMemory()

    print(f"\n=== Live console trace ===")
    print(f"Phrase: «{phrase}» ({len(phrase.split())} words)")
    print(f"Duration: {duration}s, dt={dt}s, wps={wps}\n")
    print(f"{'tick':>5} {'time':>6} {'phase_var':>10} {'mem':>4} "
          f"{'recall':>30} {'sim':>6}")
    print("-" * 75)

    for tick in range(n_ticks):
        text_chans = text_adapter.encode()
        audio_chans = audio_adapter.encode(simulate_audio(tick, dt))
        hrv_chans = hrv_adapter.encode(simulate_hrv(tick, dt))
        channels = np.concatenate([text_chans, audio_chans, hrv_chans])

        s_before = resonator.state().copy()
        resonator.step(channels, dt=dt)
        resonator.hebbian_update(channels)

        if text_adapter.at_peak() and text_adapter.current_word:
            memory.add(s_before, text_adapter.current_word, resonator.state(),
                       resonator.time_osc.vector())

        # Live recall — what does system «remember» right now?
        matches = memory.recall(resonator.state(), top_k=1)
        recall_word = matches[0].action if matches else "—"
        recall_sim = 0.0
        if matches:
            current = resonator.state()
            target = matches[0].state_before
            cn, tn = np.linalg.norm(current), np.linalg.norm(target)
            if cn > 1e-8 and tn > 1e-8:
                recall_sim = float(np.dot(current, target) / (cn * tn))

        # Print every 2 ticks для readability
        if tick % 2 == 0:
            marker = "▶" if (text_adapter.at_peak() and text_adapter.current_word) else " "
            print(f"{tick:>5} {tick*dt:>6.2f} {resonator.phase_variance():>10.3f} "
                  f"{len(memory.entries):>4} {marker} {recall_word:>28} "
                  f"{recall_sim:>6.2f}")


# ── Matplotlib live animation ─────────────────────────────────────────────

def run_matplotlib_live(phrase: str, duration: float, dt: float, wps: float,
                        seed: int = 42) -> None:
    """matplotlib FuncAnimation — live updating panels."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    n_ticks = int(duration / dt)
    text_adapter = StreamingTextAdapter(words_per_second=wps, dt=dt, seed=seed)
    text_adapter.push_text(phrase)
    audio_adapter = AudioAdapter()
    hrv_adapter = HRVAdapter()

    resonator = MultiChannelResonator(n_input_channels=24, seed=seed)
    memory = ResonatorMemory()

    # State trackers для plotting
    phase_var_history = []
    similarity_matrix = []  # rows = ticks, cols = memory entries (variable size)
    word_labels = []  # ordered list as they're added к memory

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 3, 1], hspace=0.4)

    ax_phase = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])
    ax_text = fig.add_subplot(gs[2])
    ax_text.axis('off')

    phase_line, = ax_phase.plot([], [], color='#4f46e5', lw=1.0)
    ax_phase.axhline(0.7, color='#ef4444', ls='--', lw=0.6, alpha=0.5)
    ax_phase.set_xlim(0, duration)
    ax_phase.set_ylim(0, 1)
    ax_phase.set_xlabel('time (s)')
    ax_phase.set_ylabel('phase variance')
    ax_phase.set_title('Dissonance dynamics (live)')
    ax_phase.grid(alpha=0.3)

    heat_im = ax_heat.imshow(np.zeros((1, n_ticks)), aspect='auto', cmap='hot',
                              vmin=0, vmax=1, interpolation='nearest',
                              extent=[0, duration, 0.5, 1.5])
    ax_heat.set_xlabel('time (s)')
    ax_heat.set_ylabel('remembered word ↑')
    ax_heat.set_title('Memory recall heatmap — bright = «system помнит» это слово right now')

    text_label = ax_text.text(0.5, 0.5, '', fontsize=14, ha='center',
                               family='monospace', transform=ax_text.transAxes)

    fig.suptitle(f'Live monitoring — phrase: «{phrase}»',
                 fontsize=12, weight='bold')

    state = {'tick': 0}

    def update(frame):
        tick = state['tick']
        if tick >= n_ticks:
            return phase_line, heat_im, text_label

        text_chans = text_adapter.encode()
        audio_chans = audio_adapter.encode(simulate_audio(tick, dt))
        hrv_chans = hrv_adapter.encode(simulate_hrv(tick, dt))
        channels = np.concatenate([text_chans, audio_chans, hrv_chans])

        s_before = resonator.state().copy()
        resonator.step(channels, dt=dt)
        resonator.hebbian_update(channels)

        if text_adapter.at_peak() and text_adapter.current_word:
            memory.add(s_before, text_adapter.current_word, resonator.state(),
                       resonator.time_osc.vector())
            word_labels.append(text_adapter.current_word)

        phase_var_history.append(resonator.phase_variance())

        # Compute similarity к each memory entry
        current = resonator.state()
        cn = np.linalg.norm(current)
        sims_per_entry = []
        for entry in memory.entries:
            tn = np.linalg.norm(entry.state_before)
            if cn > 1e-8 and tn > 1e-8:
                sims_per_entry.append(
                    float(np.dot(current, entry.state_before) / (cn * tn))
                )
            else:
                sims_per_entry.append(0.0)
        # Normalize к [0, 1] (cosine ∈ [-1, 1])
        sims_per_entry = [(s + 1) / 2 for s in sims_per_entry]
        similarity_matrix.append(sims_per_entry)

        # Update phase variance line
        times = np.arange(len(phase_var_history)) * dt
        phase_line.set_data(times, phase_var_history)

        # Update heatmap — pad rows к max(memory_size) консistent
        n_mem = len(memory.entries)
        if n_mem > 0:
            # Build matrix (n_mem, len(history))
            mat = np.zeros((n_mem, len(similarity_matrix)))
            for j, row in enumerate(similarity_matrix):
                for i, s in enumerate(row):
                    mat[i, j] = s
            heat_im.set_data(mat)
            heat_im.set_extent([0, duration, n_mem + 0.5, 0.5])
            ax_heat.set_ylim(n_mem + 0.5, 0.5)
            # Update y-tick labels
            ax_heat.set_yticks(np.arange(1, n_mem + 1))
            ax_heat.set_yticklabels(word_labels[::-1])

        # Update current top match label
        if memory.entries:
            best_idx = max(range(n_mem), key=lambda i: sims_per_entry[i])
            best_word = memory.entries[best_idx].action
            best_sim = sims_per_entry[best_idx]
            text_label.set_text(
                f"tick {tick:3d} (t={tick*dt:.1f}s)   "
                f"phase_var={phase_var_history[-1]:.2f}   "
                f"top recall: «{best_word}» (sim={best_sim:.2f})"
            )
        else:
            text_label.set_text(f"tick {tick:3d}   phase_var={phase_var_history[-1]:.2f}   "
                                f"memory empty")

        state['tick'] += 1
        return phase_line, heat_im, text_label

    anim = FuncAnimation(fig, update, frames=n_ticks, interval=int(dt * 1000),
                         blit=False, repeat=False)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phrase', type=str,
                        default="settling into focus working steadily mind clear gentle progress")
    parser.add_argument('--duration', type=float, default=15.0)
    parser.add_argument('--dt', type=float, default=0.1)
    parser.add_argument('--wps', type=float, default=2.5)
    parser.add_argument('--no-anim', action='store_true',
                        help='Console-only output (no matplotlib window)')
    args = parser.parse_args()

    if args.no_anim:
        run_console_live(args.phrase, args.duration, args.dt, args.wps)
    else:
        run_matplotlib_live(args.phrase, args.duration, args.dt, args.wps)


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
