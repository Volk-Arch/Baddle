"""Closed-loop demonstration: text → wave → text reconstruction.

Workflow:
1. TimeOscillator generates time waves (multi-period — circadian/ultradian/infradian)
2. StreamingTextAdapter delivers phrase word-by-word через resonator
3. Resonator integrates words into state trajectory; memory stores tuples
4. After phrase delivered, run reverse_recall from final state — walks
   backwards через memory chain matching states
5. Compare original word sequence vs reconstructed

Это и есть «генерим волны времени → нагенерим текст → воспроизведем
обратно». Если architecture coherent — reconstruction должна быть close
к original. Lossy (phase drift, state degeneracy) но recoverable.

Usage:
    python inverse_demo.py
    python inverse_demo.py --phrase "different test phrase"
    python inverse_demo.py --tick 0.05 --wps 5  # faster delivery
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    DIM_INTERNAL, MultiChannelResonator, ResonatorMemory, WaveGenerator,
)
from streaming_text import StreamingTextAdapter


DEFAULT_PHRASES = [
    "calm relaxed peaceful breathing slowly mindfully present settled",
    "excited engaged active alert ready focused intense",
    "anxious worried tense stressed overwhelmed pressure pounding",
]


def encode_text_only(adapter: StreamingTextAdapter, n_total_channels: int = 32) -> np.ndarray:
    """Pad text adapter output к full channel array — text channels 0-7,
    rest zeros (no other modalities в pure text demo)."""
    text_chans = adapter.encode()
    rest = np.zeros(n_total_channels - adapter.n_channels)
    return np.concatenate([text_chans, rest])


def run_forward(phrase: str, words_per_second: float = 3.0, dt: float = 0.1,
                seed: int = 42) -> dict:
    """Stream phrase through resonator. Records memory + state trajectory."""
    text_adapter = StreamingTextAdapter(
        words_per_second=words_per_second, dt=dt, seed=seed
    )
    text_adapter.push_text(phrase)

    resonator = MultiChannelResonator(seed=seed)
    memory = ResonatorMemory()

    state_traj = []
    word_traj = []
    word_events = []  # ticks где новое слово только начало звучать

    tick = 0
    while text_adapter.has_pending():
        channels = encode_text_only(text_adapter)
        s_before = resonator.state().copy()
        resonator.step(channels, dt=dt)
        s_after = resonator.state()
        resonator.hebbian_update(channels)

        word = text_adapter.current_word
        # Record memory at peak activation — middle of word slot, where current
        # word dominates channels (smooth interpolation: ~100% current at midpoint)
        if text_adapter.at_peak() and word is not None:
            memory.add(s_before, word, s_after, resonator.time_osc.vector())
            word_events.append(tick)

        state_traj.append(s_after.copy())
        word_traj.append(word)
        tick += 1

    return {
        'phrase': phrase,
        'original_words': phrase.split(),
        'memory': memory,
        'final_state': resonator.state(),
        'state_trajectory': np.array(state_traj),
        'word_trajectory': word_traj,
        'word_events': word_events,
        'time_phase_at_end': resonator.time_osc.vector(),
        'n_ticks': tick,
    }


def run_reverse(forward_result: dict) -> dict:
    """From final_state, walk back through memory chain."""
    memory = forward_result['memory']
    final = forward_result['final_state']
    n_words = len(forward_result['original_words'])

    sequence = memory.reverse_recall(final, n_steps=n_words + 2)
    reconstructed = [item[0] for item in sequence]
    similarities = [item[2] for item in sequence]

    return {
        'reconstructed': reconstructed,
        'similarities': similarities,
    }


def compare_sequences(original: list, reconstructed: list) -> dict:
    """Compute metrics:
    - exact_match: positional match rate
    - bag_overlap: vocabulary overlap (set-wise)
    - order_preserved: are recovered words в right order vs original?
    """
    n_orig = len(original)
    n_recon = len(reconstructed)
    min_n = min(n_orig, n_recon)
    if min_n == 0:
        return {'exact_match': 0.0, 'bag_overlap': 0.0, 'order_preserved': 0.0,
                'precision': 0.0, 'recall': 0.0}

    exact_match = sum(1 for i in range(min_n) if reconstructed[i] == original[i]) / min_n

    orig_set = set(original)
    recon_set = set(reconstructed)
    overlap = orig_set & recon_set
    bag_overlap = len(overlap) / max(len(orig_set), 1)
    precision = len(overlap) / max(len(recon_set), 1)
    recall = len(overlap) / max(len(orig_set), 1)

    # Order preserved: для каждого word in overlap, проверь что relative order
    # в reconstructed matches relative order в original
    if len(overlap) >= 2:
        orig_indices = {w: original.index(w) for w in overlap}
        recon_indices = {w: reconstructed.index(w) for w in overlap}
        words = list(overlap)
        pairs_correct = 0
        pairs_total = 0
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                w1, w2 = words[i], words[j]
                orig_order = orig_indices[w1] < orig_indices[w2]
                recon_order = recon_indices[w1] < recon_indices[w2]
                if orig_order == recon_order:
                    pairs_correct += 1
                pairs_total += 1
        order_preserved = pairs_correct / pairs_total if pairs_total else 1.0
    else:
        order_preserved = 1.0

    return {
        'exact_match': exact_match,
        'bag_overlap': bag_overlap,
        'order_preserved': order_preserved,
        'precision': precision,
        'recall': recall,
    }


def plot_roundtrip(forward: dict, reverse: dict, save_path: str):
    """3-panel figure:
      - top: state trajectory L2 norm over time + word event markers
      - middle: state trajectory first 8 dims (text-adjacent oscillators)
      - bottom: comparison original vs reconstructed words
    """
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 1, hspace=0.4, height_ratios=[2, 2, 1])

    state_traj = forward['state_trajectory']
    word_events = forward['word_events']

    # Panel 1: state norm over time с word markers
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(np.linalg.norm(state_traj, axis=1), color='#4f46e5', lw=1.0)
    for tick in word_events:
        ax1.axvline(tick, color='#10b981', lw=0.6, alpha=0.5)
    ax1.set_xlabel('tick')
    ax1.set_ylabel('||state||')
    ax1.set_title('State trajectory norm — green lines = word arrivals')
    ax1.grid(alpha=0.3)

    # Panel 2: first 8 oscillator dims over time (heatmap-style)
    ax2 = fig.add_subplot(gs[1])
    n_ticks = state_traj.shape[0]
    im = ax2.imshow(state_traj[:, :16].T, aspect='auto', cmap='RdBu_r',
                    vmin=-1, vmax=1, interpolation='nearest')
    for tick in word_events:
        ax2.axvline(tick, color='black', lw=0.4, alpha=0.4)
    # Annotate words at each event tick
    words = forward['original_words']
    for i, tick in enumerate(word_events):
        if i < len(words):
            ax2.annotate(words[i], xy=(tick, -1), xytext=(tick, -1.5),
                         fontsize=8, ha='center', color='#374151')
    ax2.set_xlabel('tick')
    ax2.set_ylabel('oscillator dim (0-15)')
    ax2.set_title('Oscillator state heatmap — first 16 dims')
    plt.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)

    # Panel 3: comparison original vs reconstructed
    ax3 = fig.add_subplot(gs[2])
    ax3.axis('off')
    original = forward['original_words']
    recon = reverse['reconstructed']
    sims = reverse['similarities']

    text = "Original:       " + " ".join(original)
    ax3.text(0.01, 0.85, text, fontsize=11, family='monospace',
             color='#374151', transform=ax3.transAxes)
    text = "Reconstructed:  " + " ".join(recon)
    ax3.text(0.01, 0.55, text, fontsize=11, family='monospace',
             color='#4f46e5', transform=ax3.transAxes)
    sim_str = "Similarities:   " + " ".join(f"{s:.2f}" for s in sims)
    ax3.text(0.01, 0.25, sim_str, fontsize=10, family='monospace',
             color='#52525b', transform=ax3.transAxes)

    fig.suptitle('Wave overlay closed loop: text → state trajectory → text',
                 fontsize=13, weight='bold')
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phrase', type=str, default=DEFAULT_PHRASES[0])
    parser.add_argument('--wps', type=float, default=3.0,
                        help='Words per second (default 3)')
    parser.add_argument('--dt', type=float, default=0.1,
                        help='Tick duration in seconds')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='inverse_demo.png')
    parser.add_argument('--all-phrases', action='store_true',
                        help='Test all default phrases sequentially')
    args = parser.parse_args()

    phrases = DEFAULT_PHRASES if args.all_phrases else [args.phrase]

    for phrase in phrases:
        print(f"\n=== Phrase: «{phrase}» ===")
        print(f"  Words: {len(phrase.split())}, WPS: {args.wps}, dt: {args.dt}")

        forward = run_forward(phrase, words_per_second=args.wps,
                              dt=args.dt, seed=args.seed)
        print(f"  Forward: {forward['n_ticks']} ticks, "
              f"{len(forward['memory'].entries)} memory entries")

        reverse = run_reverse(forward)
        original = forward['original_words']
        recon = reverse['reconstructed']
        print(f"  Original:      {' '.join(original)}")
        print(f"  Reconstructed: {' '.join(recon)}")
        print(f"  Similarities: {' '.join(f'{s:.2f}' for s in reverse['similarities'])}")

        metrics = compare_sequences(original, recon)
        print(f"  Metrics: exact_match={metrics['exact_match']:.2f} "
              f"bag_overlap={metrics['bag_overlap']:.2f} "
              f"order_preserved={metrics['order_preserved']:.2f}")

        if not args.all_phrases:
            plot_roundtrip(forward, reverse, args.out)


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
