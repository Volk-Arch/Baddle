"""Wave overlay — unified demo. Single entry point для всего prototype.

Combines все aspects:
  • Type text live, words stream через resonator
  • Memory accumulates, all recall tools available on demand
  • :plot command generates current-state visualization
  • :test runs prebuilt roundtrip examples
  • :scenarios runs comparison: coherent / conflict / chaos
  • Quick access к learning + engraving experiments

Это replacement для отдельных interactive_demo + live_demo + run + inverse —
все pieces accessible from one prompt.

Usage:
    python demo.py
"""
from __future__ import annotations

import sys

import numpy as np

from wave_overlay_mvp import (
    DT, AudioAdapter, HRVAdapter, MultiChannelResonator, ResonatorMemory,
)
from streaming_text import StreamingTextAdapter


# ── Session state ─────────────────────────────────────────────────────────

class Session:
    """Holds all live state — resonator, memory, adapters."""

    def __init__(self, seed: int = 42, dt: float = 0.005, wps: float = 2.5):
        self.seed = seed
        self.dt = dt
        self.wps = wps
        self.text_adapter = StreamingTextAdapter(words_per_second=wps, dt=dt, seed=seed)
        self.audio_adapter = AudioAdapter()
        self.hrv_adapter = HRVAdapter()
        self.resonator = MultiChannelResonator(n_input_channels=24, seed=seed)
        self.memory = ResonatorMemory()
        # History для plotting
        self.phase_var_history: list[float] = []
        self.word_event_ticks: list[int] = []
        self.tick_counter = 0

    def reset(self):
        """Wipe всё."""
        self.__init__(self.seed, self.dt, self.wps)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ── Text processing ───────────────────────────────────────────────────────

def process_line(s: Session, line: str, verbose: bool = True) -> int:
    """Push text, run ticks until queue drained. Returns words processed."""
    s.text_adapter.push_text(line)
    word_count = 0
    while s.text_adapter.has_pending():
        text_chans = s.text_adapter.encode()
        audio_chans = s.audio_adapter.encode(np.random.randn(50) * 0.05)
        hrv_chans = s.hrv_adapter.encode(0.5)
        channels = np.concatenate([text_chans, audio_chans, hrv_chans])

        s_before = s.resonator.state().copy()
        s.resonator.step(channels, dt=s.dt)
        s.resonator.hebbian_update(channels)
        s.tick_counter += 1
        s.phase_var_history.append(s.resonator.phase_variance())

        if s.text_adapter.at_peak() and s.text_adapter.current_word:
            s.memory.add(s_before, s.text_adapter.current_word, s.resonator.state(),
                         s.resonator.time_osc.vector())
            s.word_event_ticks.append(s.tick_counter)
            word_count += 1
            if verbose:
                current = s.resonator.state()
                matches = s.memory.recall(current, top_k=1)
                top_word = matches[0].action if matches else "—"
                top_sim = cosine_sim(current, matches[0].state_before) if matches else 0.0
                print(f"  ▶ «{s.text_adapter.current_word:>15}»  "
                      f"phase_var={s.resonator.phase_variance():.2f}  "
                      f"recall=«{top_word}» ({top_sim:.2f})")
    return word_count


# ── Commands ──────────────────────────────────────────────────────────────

def cmd_recall(s: Session, args):
    n = int(args[0]) if args else 3
    matches = s.memory.recall(s.resonator.state(), top_k=n)
    if not matches:
        print("  Memory empty.")
        return
    current = s.resonator.state()
    print(f"  Top {len(matches)} memory matches:")
    for i, e in enumerate(matches, 1):
        sim = cosine_sim(current, e.state_before)
        print(f"    {i}. «{e.action}»  sim={sim:+.3f}")


def cmd_replay(s: Session):
    n = max(len(s.memory.entries), 1)
    seq = s.memory.reverse_recall(s.resonator.state(), n_steps=n)
    if not seq:
        print("  Cannot replay — memory empty.")
        return
    words = [item[0] for item in seq]
    sims = [item[2] for item in seq]
    print(f"  Replay (chronological):")
    print(f"    {' '.join(words)}")
    print(f"    sims: {' '.join(f'{x:.2f}' for x in sims)}")
    # Compare к actual stored order
    actual = [e.action for e in s.memory.entries]
    if words == actual:
        print(f"  ✓ Order matches stored sequence (perfect roundtrip)")
    else:
        n_correct = sum(1 for w, a in zip(words, actual) if w == a)
        print(f"  ⚠ {n_correct}/{len(actual)} positions match "
              f"(stored: {' '.join(actual)})")


def cmd_predict(s: Session):
    target = s.resonator.time_osc.vector()
    pred = s.memory.predict_state_at_time(target, top_k=5)
    if pred is None:
        print("  Not enough memory.")
        return
    sim = cosine_sim(s.resonator.state(), pred)
    matches = s.memory.recall_by_time(target, top_k=3)
    print(f"  Predicted state at this multi-period phase:")
    print(f"    sim к current: {sim:+.3f}")
    if matches:
        words = [m.action for m in matches]
        print(f"    similar past moments: {words}")


def cmd_state(s: Session):
    print(f"  phase_variance:    {s.resonator.phase_variance():.3f}")
    print(f"  state_norm:        {np.linalg.norm(s.resonator.state()):.2f}")
    print(f"  memory_entries:    {len(s.memory.entries)}")
    print(f"  total_ticks:       {s.tick_counter}")
    pm = s.resonator.per_modality_variance()
    bar = lambda v: '█' * int(v * 20)
    print(f"  per_subgroup_var:")
    print(f"    text  {pm['text']:.2f} {bar(pm['text']):20}")
    print(f"    audio {pm['audio']:.2f} {bar(pm['audio']):20}")
    print(f"    hrv   {pm['hrv']:.2f} {bar(pm['hrv']):20}")
    print(f"    video {pm['video']:.2f} {bar(pm['video']):20}")


def cmd_memory(s: Session):
    if not s.memory.entries:
        print("  Memory empty.")
        return
    words = [e.action for e in s.memory.entries]
    print(f"  Memory ({len(words)} entries):")
    print(f"    {' → '.join(words)}")


def cmd_plot(s: Session, filename: str = 'demo_state.png'):
    """Generate current state visualization."""
    import matplotlib.pyplot as plt
    if not s.memory.entries:
        print("  Cannot plot — empty session. Type text first.")
        return

    # 3 panels: phase variance + memory similarity bar + state heatmap
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.5, 1.2], hspace=0.5)

    # Phase variance
    ax1 = fig.add_subplot(gs[0])
    if s.phase_var_history:
        times = np.arange(len(s.phase_var_history)) * s.dt
        ax1.plot(times, s.phase_var_history, color='#4f46e5', lw=1.0)
        ax1.axhline(0.7, color='#ef4444', ls='--', lw=0.6, alpha=0.5)
        for tick in s.word_event_ticks:
            ax1.axvline(tick * s.dt, color='#10b981', lw=0.4, alpha=0.4)
    ax1.set_xlabel('time (s)')
    ax1.set_ylabel('phase variance')
    ax1.set_title('Dissonance dynamics — green = word arrivals')
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)

    # Memory similarity bar (current state's resonance с each stored word)
    ax2 = fig.add_subplot(gs[1])
    current = s.resonator.state()
    sims = [cosine_sim(current, e.state_before) for e in s.memory.entries]
    words = [e.action for e in s.memory.entries]
    colors = ['#10b981' if x > 0.5 else '#fbbf24' if x > 0 else '#ef4444' for x in sims]
    ax2.barh(range(len(words)), sims, color=colors)
    ax2.set_yticks(range(len(words)))
    ax2.set_yticklabels(words)
    ax2.set_xlabel('cosine similarity к current state')
    ax2.set_title('Memory recall — bright bars = currently «active» memories')
    ax2.set_xlim(-1, 1)
    ax2.axvline(0, color='black', lw=0.5)
    ax2.invert_yaxis()
    ax2.grid(axis='x', alpha=0.3)

    # State trajectory heatmap (если есть history)
    ax3 = fig.add_subplot(gs[2])
    # Reconstruct last 100 states approximately — just show current
    state_vec = current.reshape(1, -1)
    im = ax3.imshow(state_vec, aspect='auto', cmap='RdBu_r',
                    vmin=-1, vmax=1, interpolation='nearest')
    ax3.set_xlabel('oscillator index')
    ax3.set_yticks([])
    ax3.set_title('Current state vector (64 oscillators)')
    plt.colorbar(im, ax=ax3, fraction=0.04)

    fig.suptitle(f'Wave overlay state — {len(words)} memories, '
                 f'phase_var={s.resonator.phase_variance():.2f}',
                 fontsize=12, weight='bold')
    fig.savefig(filename, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {filename}")


def cmd_test(s: Session):
    """Auto-run sample phrase + reconstruction (mini inverse_demo)."""
    test_phrase = "calm relaxed peaceful breathing slowly mindfully present settled"
    print(f"  Running test roundtrip: «{test_phrase}»")
    print(f"  (resetting session first)")
    s.reset()
    process_line(s, test_phrase, verbose=False)
    matches = s.memory.reverse_recall(s.resonator.state(), n_steps=10)
    words = [m[0] for m in matches]
    original = test_phrase.split()
    n_correct = sum(1 for o, r in zip(original, words) if o == r)
    print(f"\n  Original:      {' '.join(original)}")
    print(f"  Reconstructed: {' '.join(words)}")
    print(f"  Match: {n_correct}/{len(original)} ({100*n_correct//len(original)}%)")


CALM_TEXTS = ["calm relaxed peaceful", "feeling settled grounded",
              "soft mindful awareness present", "tranquil restful"]
EXCITED_TEXTS = ["excited engaged active", "vibrant energetic alert",
                 "alive sharp focused", "intense purposeful"]
ANXIOUS_TEXTS = ["anxious worried tense", "stressed pressure pounding",
                 "racing thoughts overwhelmed"]


def _coherent_input(tick: int) -> dict:
    text = EXCITED_TEXTS[(tick // 3) % len(EXCITED_TEXTS)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.1 + 1.5,
            'hrv': float(0.75 + 0.02 * np.random.randn())}


def _conflict_input(tick: int) -> dict:
    text = CALM_TEXTS[(tick // 3) % len(CALM_TEXTS)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.8 + 1.5,
            'hrv': float(0.15 + 0.05 * np.random.randn())}


def _chaos_input(tick: int) -> dict:
    pool = CALM_TEXTS + EXCITED_TEXTS + ANXIOUS_TEXTS
    text = pool[(tick * 7 + 13) % len(pool)] if tick % 3 == 0 else None
    return {'text': text,
            'audio': np.random.randn(50) * 0.5 + (1.0 + np.sin(tick * 0.3)),
            'hrv': float(0.5 + 0.4 * np.sin(tick * 0.4))}


def _run_scenario(input_fn, n_ticks: int, seed: int = 42) -> dict:
    """Run scenario session, return final phase_var trajectory."""
    from wave_overlay_mvp import UniversalEncoder, TextAdapter
    encoder = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    res = MultiChannelResonator(n_input_channels=encoder.total_channels, seed=seed)
    mem = ResonatorMemory()
    history = []
    for tick in range(n_ticks):
        modality = input_fn(tick)
        channels = encoder.encode(**modality)
        s_before = res.state().copy()
        res.step(channels, dt=DT)
        mem.add(s_before, modality.get('text') or "silent",
                res.state(), res.time_osc.vector())
        if tick % 5 == 0:
            res.hebbian_update(channels)
        history.append(res.phase_variance())
    return {'phase_variance': np.array(history)}


def cmd_scenarios(s: Session):
    """Quick comparison: coherent / conflict / chaos × 100 ticks each."""
    print("  Running 3 scenarios × 100 ticks (synthetic input, no typing)...")
    print(f"  {'scenario':<12} {'final phase_var':>16} {'mean':>10}")
    print("  " + "-" * 45)
    for label, fn in [('coherent', _coherent_input),
                      ('conflict', _conflict_input),
                      ('chaos', _chaos_input)]:
        r = _run_scenario(fn, 100)
        v = r['phase_variance']
        print(f"  {label:<12} {v[-1]:>16.3f} {v.mean():>10.3f}")


def print_help():
    print("""
  ─── Type text to add к memory ───

  ─── Commands ───
  :recall [N]   — top-N memory matches к current state (default 3)
  :replay       — reconstruct full sequence via reverse_recall
  :predict      — predict expected state at current time-phase
  :state        — current resonator metrics + per-subgroup bars
  :memory       — list all stored words
  :plot [file]  — save current-state PNG (default demo_state.png)
  :test         — auto-run test phrase + show reconstruction
  :scenarios    — quick coherent/conflict/chaos comparison
  :forget       — clear memory + reset resonator
  :help         — this help
  :quit / :q    — exit
""")


# ── Main loop ─────────────────────────────────────────────────────────────

INTRO = """
═══════════════════════════════════════════════════════════════════════
  Wave Overlay Demo — typing-driven prototype
═══════════════════════════════════════════════════════════════════════

  Type text to stream через resonator. Words запоминаются в memory.
  Use :replay to reconstruct, :recall to see active memories,
  :plot для visual snapshot. :help for full command list.

  Quick try:
    you> calm relaxed peaceful
    you> :replay
    you> :recall 5
    you> :plot
"""


def main():
    print(INTRO)
    print("  Loading sentence-transformer model...\n")
    session = Session()
    print("  Ready.\n")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return

        if not line:
            continue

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
                cmd_recall(session, args)
            elif cmd == "replay":
                cmd_replay(session)
            elif cmd == "predict":
                cmd_predict(session)
            elif cmd == "state":
                cmd_state(session)
            elif cmd == "memory":
                cmd_memory(session)
            elif cmd == "plot":
                cmd_plot(session, args[0] if args else 'demo_state.png')
            elif cmd == "test":
                cmd_test(session)
            elif cmd == "scenarios":
                cmd_scenarios(session)
            elif cmd == "forget":
                session.reset()
                print("  Reset.")
            else:
                print(f"  Unknown: :{cmd}. Type :help.")
            continue

        process_line(session, line)
        print(f"  → memory: {len(session.memory.entries)} entries, "
              f"phase_var={session.resonator.phase_variance():.3f}, "
              f"ticks: {session.tick_counter}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
