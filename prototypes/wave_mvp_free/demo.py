"""demo.py — interactive REPL для parameter-free wave architecture.

Type text → words stream через resonator (phase-coupled drive). Memory
accumulates per-word phase snapshots. Recall via circular similarity.

Commands:
    :recall [N]   — top-N memory matches к current resonator state
    :replay       — chronological list stored words
    :state        — coherence / distinctness / W norms
    :memory       — list all memory entries
    :plot [file]  — save polar phase plot + R(tick)
    :test         — auto-run sample phrase, show recall accuracy
    :forget       — reset everything
    :help / :quit

Пример flow:
    you> calm relaxed peaceful
        → 3 word events, phase snapshots stored, R reported
    you> :recall
        → top similar memories к current state
    you> :plot
        → save state visualization

Run: python demo.py
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Optional
import numpy as np

from core import RelationalResonator, TimeWaves
from adapter import StreamingPhaseAdapter
from memory import PhaseMemory
from generator import WaveGenerator, EmissionEvent
from config import Configuration


N_UNITS = 64
N_INPUT_CHANNELS = 24
N_TIME_CHANNELS = TimeWaves.N_CHANNELS  # 3 (circadian / ultradian / infradian)
N_FEEDBACK_CHANNELS = 6  # echo от собственных emissions — loop closure
N_CHANNELS = N_INPUT_CHANNELS + N_TIME_CHANNELS + N_FEEDBACK_CHANNELS  # 33 total

# Per-tick simulated time advancement (sec). Real wall-clock дает 5ms но
# для observable rhythm dynamics в demo используем faster simulated time.
# Не magic — пользователь может пройти full circadian cycle в ~24k ticks.
TICK_SECONDS = 1.0

# Feedback duration после emission — echoic memory window.
# 50 ticks ≈ 50 sec biologically motivated (visual afterimage, echoic memory).
FEEDBACK_DURATION_TICKS = 50


class Session:
    def __init__(self, seed: int = 42, words_per_tick: float = 0.04,
                 tick_seconds: float = TICK_SECONDS, sync_time_to_now: bool = True):
        self.seed = seed
        self.words_per_tick = words_per_tick
        self.tick_seconds = tick_seconds
        self.adapter = StreamingPhaseAdapter(
            words_per_tick=words_per_tick, n_channels=N_INPUT_CHANNELS, seed=seed,
        )
        self.resonator = RelationalResonator(
            n_units=N_UNITS, n_channels=N_CHANNELS, seed=seed,
        )
        self.time_waves = TimeWaves(sync_to_now=sync_time_to_now)
        self.memory = PhaseMemory()
        self.generator = WaveGenerator(self.resonator)
        self.coherence_history: list[float] = []
        self.distinctness_history: list[float] = []
        self.events: list[EmissionEvent] = []
        # Loop closure — echoic memory of recent emission phases
        self.last_emission: Optional[EmissionEvent] = None
        self.tick = 0

    def reset(self):
        self.__init__(self.seed, self.words_per_tick, self.tick_seconds)

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Save full session state в directory.

        Layout:
            <path>/config.json     — system configuration
            <path>/arrays.npz      — все numpy arrays (resonator + memory)
            <path>/metadata.json   — non-array state (time, gen, mem meta)
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Config — derived от current Session settings
        config = Configuration(
            n_units=N_UNITS,
            n_input_channels=N_INPUT_CHANNELS,
            n_time_channels=N_TIME_CHANNELS,
            n_feedback_channels=N_FEEDBACK_CHANNELS,
            feedback_duration_ticks=FEEDBACK_DURATION_TICKS,
            tick_seconds=self.tick_seconds,
            words_per_tick=self.words_per_tick,
            seed=self.seed,
        )
        config.save(path / 'config.json')

        # Numpy arrays
        r_state = self.resonator.save_state()
        m_state = self.memory.save_state()
        arrays = {f'r_{k}': v for k, v in r_state.items() if isinstance(v, np.ndarray)}
        arrays['m_phases_snapshots'] = m_state['phases_snapshots']
        np.savez(path / 'arrays.npz', **arrays)

        # JSON metadata
        meta = {
            'time_waves': self.time_waves.save_state(),
            'memory_meta': m_state['meta'],
            'generator': self.generator.save_state(),
            'tick': int(self.tick),
            'resonator_first_step': bool(r_state['first_step']),
            'last_emission': (
                {
                    'tick': self.last_emission.tick,
                    'kind': self.last_emission.kind,
                    'phases': self.last_emission.phases.tolist(),
                    'coherence': float(self.last_emission.coherence),
                    'distinctness': float(self.last_emission.distinctness),
                    'note': self.last_emission.note,
                } if self.last_emission else None
            ),
            'coherence_history': list(self.coherence_history),
            'distinctness_history': list(self.distinctness_history),
            'events': [
                {
                    'tick': e.tick, 'kind': e.kind,
                    'phases': e.phases.tolist(),
                    'coherence': float(e.coherence),
                    'distinctness': float(e.distinctness),
                    'note': e.note,
                } for e in self.events
            ],
        }
        with open(path / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def load(self, path: Path | str) -> None:
        """Restore session state from directory saved via .save()."""
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"State directory not found: {path}")

        config = Configuration.load(path / 'config.json')
        # Topology must match current Session N_UNITS/N_CHANNELS — soft check
        if config.n_units != N_UNITS or config.n_channels != N_CHANNELS:
            raise ValueError(
                f"Config mismatch: saved n_units={config.n_units}, "
                f"n_channels={config.n_channels}; current N_UNITS={N_UNITS}, "
                f"N_CHANNELS={N_CHANNELS}"
            )

        arrays = np.load(path / 'arrays.npz', allow_pickle=False)
        with open(path / 'metadata.json', 'r', encoding='utf-8') as f:
            meta = json.load(f)

        # Resonator arrays
        r_state = {k[2:]: arrays[k] for k in arrays.files if k.startswith('r_')}
        r_state['first_step'] = meta['resonator_first_step']
        self.resonator.load_state(r_state)

        # Time waves
        self.time_waves.load_state(meta['time_waves'])

        # Memory
        self.memory.load_state({
            'phases_snapshots': arrays['m_phases_snapshots'],
            'meta': meta['memory_meta'],
        })

        # Generator
        self.generator.load_state(meta['generator'])

        # Session-level
        self.tick = int(meta['tick'])
        self.coherence_history = list(meta['coherence_history'])
        self.distinctness_history = list(meta['distinctness_history'])
        last_em = meta.get('last_emission')
        if last_em:
            self.last_emission = EmissionEvent(
                tick=last_em['tick'], kind=last_em['kind'],
                phases=np.array(last_em['phases']),
                coherence=last_em['coherence'],
                distinctness=last_em['distinctness'],
                note=last_em['note'],
            )
        else:
            self.last_emission = None
        self.events = [
            EmissionEvent(
                tick=e['tick'], kind=e['kind'],
                phases=np.array(e['phases']),
                coherence=e['coherence'], distinctness=e['distinctness'],
                note=e['note'],
            ) for e in meta.get('events', [])
        ]
        # Reset adapter (not persisted — typing pipeline)
        self.adapter.reset()

    def _feedback_phases(self) -> np.ndarray:
        """Echo phases от last emission — loop closure feedback channel.

        Если recent emission в окне FEEDBACK_DURATION — return first
        N_FEEDBACK_CHANNELS phases от emission. Если нет — zeros.
        """
        if self.last_emission is None:
            return np.zeros(N_FEEDBACK_CHANNELS)
        age = self.tick - self.last_emission.tick
        if age > FEEDBACK_DURATION_TICKS:
            return np.zeros(N_FEEDBACK_CHANNELS)
        return self.last_emission.phases[:N_FEEDBACK_CHANNELS].copy()

    def process_text(self, text: str, verbose: bool = True) -> int:
        """Push text + run ticks until adapter drained."""
        self.adapter.push_text(text)
        word_count = 0
        while self.adapter.has_pending():
            input_phases = self.adapter.encode()
            self.time_waves.step(self.tick_seconds)
            time_phases = self.time_waves.phases()
            feedback_phases = self._feedback_phases()
            ch_phases = np.concatenate([input_phases, time_phases, feedback_phases])
            self.resonator.step(ch_phases)
            self.tick += 1

            # Generator observes, может эмиттить event
            event = self.generator.observe()
            if event is not None:
                self.events.append(event)
                self.last_emission = event  # loop closure — feedback на следующие ticks
                if verbose:
                    icon = {'focus': '◉', 'recall': '↺', 'dissonance': '✗'}[event.kind]
                    print(f"      {icon} [{event.kind}] {event.note}")
            coh = self.resonator.coherence()
            dist = self.resonator.distinctness()
            self.coherence_history.append(coh)
            self.distinctness_history.append(dist)

            if self.adapter.at_peak() and self.adapter.current_word:
                self.memory.add(
                    word=self.adapter.current_word,
                    phases=self.resonator.phases,
                    coherence=coh,
                    distinctness=dist,
                    tick=self.tick,
                )
                word_count += 1
                if verbose:
                    matches = self.memory.recall(self.resonator.phases, top_k=1)
                    if matches:
                        sim, top = matches[0]
                        recall_word = top.word if top.word != self.adapter.current_word else \
                                      (matches[1][1].word if len(matches) > 1 else "—")
                        print(f"  ▶ «{self.adapter.current_word:>15}»  "
                              f"R={coh:.2f}  D={dist:.2f}  "
                              f"recall=«{recall_word}» ({sim:.2f})")
                    else:
                        print(f"  ▶ «{self.adapter.current_word:>15}»  "
                              f"R={coh:.2f}  D={dist:.2f}")
        return word_count


# ── Commands ──────────────────────────────────────────────────────────────

def cmd_recall(s: Session, args):
    n = int(args[0]) if args else 3
    matches = s.memory.recall(s.resonator.phases, top_k=n)
    if not matches:
        print("  Memory empty.")
        return
    print(f"  Top {len(matches)} matches к current resonator state:")
    for i, (sim, e) in enumerate(matches, 1):
        print(f"    {i}. «{e.word}»  similarity={sim:+.3f}  R={e.coherence:.2f}  tick={e.tick}")


def cmd_replay(s: Session):
    if not s.memory.entries:
        print("  Memory empty.")
        return
    seq = s.memory.replay()
    print(f"  Stored sequence ({len(seq)} entries):")
    print(f"    {' '.join(seq)}")
    # Reverse recall — что возвращается к current state
    rr = s.memory.reverse_recall(s.resonator.phases, n_steps=len(seq))
    rr_words = [w for w, _, _ in rr]
    if rr_words == seq:
        print(f"  ✓ Reverse recall matches stored order")
    else:
        n_match = sum(1 for a, b in zip(rr_words, seq) if a == b)
        print(f"  Reverse recall ({n_match}/{len(seq)} positions):")
        print(f"    {' '.join(rr_words)}")


def cmd_state(s: Session):
    rs = s.resonator.relation_strength()
    tw = s.time_waves.phases()
    print(f"  coherence (R):       {s.resonator.coherence():.3f}")
    print(f"  distinctness:        {s.resonator.distinctness():.3f}")
    print(f"  ||W_in||:            {rs['W_in_norm']:.2f}  max |w|: {rs['W_in_max']:.2f}")
    print(f"  ||W_internal||:      {rs['W_internal_norm']:.2f}  max |w|: {rs['W_internal_max']:.2f}")
    print(f"  time waves (rad):    circadian={tw[0]:.2f}  ultradian={tw[1]:.2f}  infradian={tw[2]:.2f}")
    print(f"  simulated time:      {s.time_waves.t_seconds:.0f}s ({s.time_waves.t_seconds/3600:.1f}h)")
    print(f"  memory entries:      {len(s.memory)}")
    print(f"  ticks total:         {s.tick}")


def cmd_memory(s: Session):
    if not s.memory.entries:
        print("  Memory empty.")
        return
    print(f"  Memory ({len(s.memory)} entries):")
    for i, e in enumerate(s.memory.entries):
        print(f"    [{i:>3}] tick={e.tick:>5}  R={e.coherence:.2f} D={e.distinctness:.2f}  «{e.word}»")


def cmd_plot(s: Session, filename: str = 'demo_state.png'):
    import matplotlib.pyplot as plt
    if not s.memory.entries:
        print("  Cannot plot — empty session.")
        return
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)

    # R + D over time
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(s.coherence_history, label='R (coherence)', color='#10b981', lw=1.0)
    ax.plot(s.distinctness_history, label='D (distinctness)', color='#7c3aed', lw=1.0)
    for e in s.memory.entries:
        ax.axvline(e.tick, color='gray', lw=0.3, alpha=0.4)
    ax.set_xlabel('tick')
    ax.set_ylabel('value')
    ax.set_ylim(0, 1.05)
    ax.set_title('Coherence + distinctness trajectory')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Memory similarity к current state — bar
    ax = fig.add_subplot(gs[0, 1])
    sims = [
        s.memory.circular_similarity(s.resonator.phases, e.phases_snapshot)
        for e in s.memory.entries
    ]
    words = [e.word for e in s.memory.entries]
    colors = ['#10b981' if x > 0.5 else '#fbbf24' if x > 0.3 else '#ef4444' for x in sims]
    ax.barh(range(len(words)), sims, color=colors)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words, fontsize=8)
    ax.set_xlabel('circular similarity к current')
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title('Memory similarity (bright = active)')
    ax.grid(axis='x', alpha=0.3)

    # Final phases polar
    ax = fig.add_subplot(gs[1, 0], projection='polar')
    ax.scatter(s.resonator.phases, np.ones(N_UNITS),
               c='#7c3aed', s=20, alpha=0.6)
    ax.set_yticks([])
    ax.set_title('Resonator phases (current)')

    # W_in heatmap
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(s.resonator.W_in, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xlabel('channel')
    ax.set_ylabel('oscillator')
    ax.set_title('W_in (channel → osc relations)')
    import matplotlib.pyplot as plt
    plt.colorbar(im, ax=ax, fraction=0.04)

    fig.suptitle(f'wave_mvp_free state — {len(s.memory)} memories, '
                 f'R={s.resonator.coherence():.2f}',
                 fontsize=12, weight='bold')
    fig.savefig(filename, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {filename}")


def cmd_rollout(s: Session, args):
    """Predictive rollout — simulate forward с hypothetical text."""
    if not args:
        print("  Usage: :rollout <text>")
        return
    text = " ".join(args)
    # Encode hypothetical text → phases (single shot, no streaming)
    from adapter import PhaseTextAdapter
    static_adapter = PhaseTextAdapter(n_channels=N_INPUT_CHANNELS, seed=s.seed)
    hyp_input = static_adapter.encode(text)
    # Append current time waves + feedback echo (zeros для hypothetical, no emission yet)
    time_phases = s.time_waves.phases()
    feedback_phases = np.zeros(N_FEEDBACK_CHANNELS)
    hyp_full = np.concatenate([hyp_input, time_phases, feedback_phases])

    n_steps = 50
    result = s.generator.rollout(n_steps, hyp_full)
    print(f"  Rollout «{text}» × {n_steps} ticks (snapshot/restore):")
    print(f"    Final R: {result['final_coherence']:.3f} "
          f"(actual stays {s.resonator.coherence():.3f})")
    print(f"    Final D: {result['final_distinctness']:.3f}")
    coh_traj = result['coherence_trajectory']
    print(f"    R trajectory: start={coh_traj[0]:.2f}  "
          f"mid={coh_traj[len(coh_traj)//2]:.2f}  end={coh_traj[-1]:.2f}")


def cmd_spontaneous(s: Session):
    """Check для strong resonance с past memory (z > 2 outlier)."""
    event = s.generator.spontaneous(s.memory)
    if event is None:
        if len(s.memory) < 5:
            print("  Memory too small (<5 entries) для spontaneous detection.")
        else:
            print("  No strong resonance — no past pattern stands out z > 2σ.")
        return
    print(f"  ↺ Spontaneous resonance: {event.note}")
    print(f"     R={event.coherence:.2f}  D={event.distinctness:.2f}")


def cmd_events(s: Session):
    """List all emission events from this session."""
    if not s.events:
        print("  No events emitted yet.")
        return
    print(f"  {len(s.events)} emission events:")
    by_kind = {}
    for ev in s.events:
        by_kind.setdefault(ev.kind, []).append(ev)
    for kind, evs in by_kind.items():
        icon = {'focus': '◉', 'recall': '↺', 'dissonance': '✗'}[kind]
        print(f"    {icon} {kind}: {len(evs)}")
        for ev in evs[-3:]:  # last 3
            print(f"      tick {ev.tick}: {ev.note}")


def cmd_save(s: Session, args):
    """Save session state к directory."""
    if not args:
        print("  Usage: :save <directory>")
        return
    path = Path(args[0])
    try:
        s.save(path)
        print(f"  ✓ Saved session к {path}")
        print(f"     config.json + arrays.npz + metadata.json")
        print(f"     {len(s.memory)} memory entries, {len(s.events)} events, "
              f"{s.tick} ticks")
    except Exception as e:
        print(f"  ✗ Save failed: {e}")


def cmd_load(s: Session, args):
    """Load session state from directory."""
    if not args:
        print("  Usage: :load <directory>")
        return
    path = Path(args[0])
    try:
        s.load(path)
        print(f"  ✓ Loaded session from {path}")
        print(f"     {len(s.memory)} memory entries, {len(s.events)} events, "
              f"{s.tick} ticks")
        print(f"     R={s.resonator.coherence():.3f}  D={s.resonator.distinctness():.3f}")
    except Exception as e:
        print(f"  ✗ Load failed: {e}")


def cmd_test(s: Session):
    test_phrase = "calm relaxed peaceful breathing slowly mindfully present settled"
    print(f"  Running test roundtrip: «{test_phrase}»")
    print(f"  (resetting session first)")
    s.reset()
    s.process_text(test_phrase, verbose=False)
    rr = s.memory.reverse_recall(s.resonator.phases, n_steps=8)
    rr_words = [w for w, _, _ in rr]
    original = test_phrase.split()
    n_match = sum(1 for o, r in zip(original, rr_words) if o == r)
    print(f"\n  Original:      {' '.join(original)}")
    print(f"  Reconstructed: {' '.join(rr_words)}")
    print(f"  Match: {n_match}/{len(original)} ({100*n_match//len(original)}%)")


def print_help():
    print("""
  ─── Type text to add к memory ───

  ─── Commands ───
  :recall [N]    — top-N memory matches к current state (default 3)
  :replay        — stored sequence + reverse-recall reconstruction
  :state         — resonator metrics + relation strengths
  :memory        — list all memory entries chronologically
  :events        — list emission events (focus / recall / dissonance)
  :spontaneous   — check для strong past pattern resonance (z > 2σ)
  :rollout TEXT  — predictive rollout без mutation (snapshot/restore)
  :save DIR      — save session state к directory
  :load DIR      — load session state from directory
  :plot [file]   — save state visualization (default demo_state.png)
  :test          — auto-run test phrase + reconstruction
  :forget        — clear memory + reset resonator
  :help          — this help
  :quit / :q     — exit
""")


INTRO = """
═══════════════════════════════════════════════════════════════════════
  wave_mvp_free — parameter-free wave architecture demo
═══════════════════════════════════════════════════════════════════════

  Type text → channel phases → relational resonator. Memory accumulates
  per-word snapshots. Никаких magic strengths — только topology + relations.

  Quick try:
    you> calm relaxed peaceful
    you> :recall 5
    you> :state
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
            elif cmd == "state":
                cmd_state(session)
            elif cmd == "memory":
                cmd_memory(session)
            elif cmd == "events":
                cmd_events(session)
            elif cmd == "spontaneous":
                cmd_spontaneous(session)
            elif cmd == "rollout":
                cmd_rollout(session, args)
            elif cmd == "save":
                cmd_save(session, args)
            elif cmd == "load":
                cmd_load(session, args)
            elif cmd == "plot":
                cmd_plot(session, args[0] if args else 'demo_state.png')
            elif cmd == "test":
                cmd_test(session)
            elif cmd == "forget":
                session.reset()
                print("  Reset.")
            else:
                print(f"  Unknown: :{cmd}. Type :help.")
            continue

        session.process_text(line)
        print(f"  → memory: {len(session.memory)} entries, "
              f"R={session.resonator.coherence():.3f}, "
              f"D={session.resonator.distinctness():.3f}, "
              f"ticks: {session.tick}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
