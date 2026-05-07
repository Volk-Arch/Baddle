"""Interactive REPL — type text, watch wave dynamics, playback memory.

Каждая строка ввода:
1. Words split, queued в StreamingTextAdapter
2. Resonator processes ticks until queue drained
3. Per-word metrics printed: phase_var, top recall match, similarity
4. После line: summary state

Special commands (start с `:`):
  :recall N     — top N matches к current state (default 3)
  :replay       — reverse_recall от current state — recover sequence
  :predict      — predict_state_at_time на текущий time phase
  :state        — print current state stats
  :memory       — list all stored words
  :forget       — clear memory + reset resonator
  :help         — print commands
  :quit / :q    — exit

Usage:
    python interactive_demo.py
"""
from __future__ import annotations

import sys

import numpy as np

from wave_overlay_mvp import (
    AudioAdapter, HRVAdapter, MultiChannelResonator, ResonatorMemory,
)
from streaming_text import StreamingTextAdapter


def make_session(seed: int = 42, dt: float = 0.1, wps: float = 2.5):
    """Build fresh session components."""
    text_adapter = StreamingTextAdapter(words_per_second=wps, dt=dt, seed=seed)
    resonator = MultiChannelResonator(n_input_channels=24, seed=seed)
    memory = ResonatorMemory()
    return text_adapter, resonator, memory


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def process_line(line: str, text_adapter, resonator, memory,
                 audio_adapter, hrv_adapter, dt: float = 0.1):
    """Push line к adapter, run ticks until processed. Print per-word metrics."""
    text_adapter.push_text(line)

    word_count = 0
    while text_adapter.has_pending():
        # Synthetic baseline audio + HRV — minimum signal не distorts text
        text_chans = text_adapter.encode()
        audio_chans = audio_adapter.encode(np.random.randn(50) * 0.05)
        hrv_chans = hrv_adapter.encode(0.5)
        channels = np.concatenate([text_chans, audio_chans, hrv_chans])

        s_before = resonator.state().copy()
        resonator.step(channels, dt=dt)
        resonator.hebbian_update(channels)

        if text_adapter.at_peak() and text_adapter.current_word:
            memory.add(s_before, text_adapter.current_word, resonator.state(),
                       resonator.time_osc.vector())
            word_count += 1
            # Per-word print
            current = resonator.state()
            matches = memory.recall(current, top_k=1)
            top_word = matches[0].action if matches else "—"
            top_sim = cosine_sim(current, matches[0].state_before) if matches else 0.0
            print(f"  ▶ «{text_adapter.current_word:>14}»  "
                  f"phase_var={resonator.phase_variance():.2f}  "
                  f"top_recall=«{top_word}» ({top_sim:.2f})")

    return word_count


def cmd_recall(memory, resonator, args):
    """Top-k matches к current state."""
    n = int(args[0]) if args else 3
    matches = memory.recall(resonator.state(), top_k=n)
    if not matches:
        print("  Memory empty.")
        return
    current = resonator.state()
    print(f"  Top {len(matches)} memory matches к current state:")
    for i, entry in enumerate(matches, 1):
        sim = cosine_sim(current, entry.state_before)
        print(f"    {i}. «{entry.action}»  sim={sim:.3f}")


def cmd_replay(memory, resonator):
    """reverse_recall — recover sequence от current state."""
    n = max(len(memory.entries), 1)
    sequence = memory.reverse_recall(resonator.state(), n_steps=n)
    if not sequence:
        print("  Cannot replay — memory empty или state degenerate.")
        return
    words = [item[0] for item in sequence]
    sims = [item[2] for item in sequence]
    print(f"  Replay (chronological order):")
    print(f"    {' '.join(words)}")
    print(f"    similarities: {' '.join(f'{s:.2f}' for s in sims)}")


def cmd_predict(memory, resonator):
    """Predict state at current multi-period time phase."""
    target_phase = resonator.time_osc.vector()
    pred = memory.predict_state_at_time(target_phase, top_k=5)
    if pred is None:
        print("  Not enough memory для prediction.")
        return
    current = resonator.state()
    sim = cosine_sim(current, pred)
    print(f"  Predicted state at this multi-period phase:")
    print(f"    similarity к current: {sim:.3f}")
    print(f"    norm: {np.linalg.norm(pred):.2f}")
    matches = memory.recall_by_time(target_phase, top_k=3)
    if matches:
        print(f"    similar past moments: {[m.action for m in matches]}")


def cmd_state(resonator, memory):
    """Print current state stats."""
    print(f"  phase_variance:    {resonator.phase_variance():.3f}")
    print(f"  state_norm:        {np.linalg.norm(resonator.state()):.2f}")
    print(f"  memory_entries:    {len(memory.entries)}")
    pm = resonator.per_modality_variance()
    print(f"  per_modality_var:  text={pm['text']:.2f} audio={pm['audio']:.2f} "
          f"hrv={pm['hrv']:.2f} video={pm['video']:.2f}")
    pm_groups = resonator.subgroup_phase_variance(n_groups=4)
    print(f"  subgroup_var:      {pm_groups}")


def cmd_memory(memory):
    """List all stored words."""
    if not memory.entries:
        print("  Memory empty.")
        return
    words = [e.action for e in memory.entries]
    print(f"  Memory ({len(words)} entries): {' '.join(words)}")


def print_help():
    print("""
  Commands:
    :recall [N]   — top-N memory matches к current state (default 3)
    :replay       — reconstruct sequence from current state via reverse_recall
    :predict      — predict expected state at current time-phase intersection
    :state        — show current resonator metrics
    :memory       — list all stored words
    :forget       — clear memory + reset resonator
    :help         — this help
    :quit / :q    — exit

  Or just type text — words will be streamed через resonator.
""")


def main():
    print("=== Wave Overlay Interactive REPL ===")
    print("Loading sentence-transformer model...\n")
    text_adapter, resonator, memory = make_session()
    audio_adapter = AudioAdapter()
    hrv_adapter = HRVAdapter()
    print("Model loaded. Type text or :help for commands.\n")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return

        if not line:
            continue

        # Command
        if line.startswith(":"):
            parts = line[1:].split()
            if not parts:
                continue
            cmd, args = parts[0].lower(), parts[1:]
            if cmd in ("quit", "q", "exit"):
                print("bye.")
                return
            elif cmd == "help":
                print_help()
            elif cmd == "recall":
                cmd_recall(memory, resonator, args)
            elif cmd == "replay":
                cmd_replay(memory, resonator)
            elif cmd == "predict":
                cmd_predict(memory, resonator)
            elif cmd == "state":
                cmd_state(resonator, memory)
            elif cmd == "memory":
                cmd_memory(memory)
            elif cmd == "forget":
                text_adapter, resonator, memory = make_session()
                audio_adapter = AudioAdapter()
                hrv_adapter = HRVAdapter()
                print("  Memory wiped. Resonator reset.")
            else:
                print(f"  Unknown command: :{cmd}. Type :help.")
            continue

        # Text input — process через resonator
        process_line(line, text_adapter, resonator, memory,
                     audio_adapter, hrv_adapter)
        print(f"  → memory now has {len(memory.entries)} entries, "
              f"phase_var={resonator.phase_variance():.3f}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
