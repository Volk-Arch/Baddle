"""tools/wave_demo.py — interactive REPL для wave_engine.

Type text → words stream через resonator. Memory accumulates per-word phase
snapshots. Recall via circular similarity. Generator emits events.

Run: python tools/wave_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

# Ensure src/ on path для standalone run
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wave_engine import Session, Configuration, EmissionEvent  # noqa: E402
from src.wave_engine.adapters import PhaseTextAdapter  # noqa: E402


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


def cmd_events(s: Session):
    if not s.events:
        print("  No events emitted yet.")
        return
    print(f"  {len(s.events)} emission events:")
    by_kind: dict[str, list[EmissionEvent]] = {}
    for ev in s.events:
        by_kind.setdefault(ev.kind, []).append(ev)
    for kind, evs in by_kind.items():
        icon = {'focus': '◉', 'recall': '↺', 'dissonance': '✗'}[kind]
        print(f"    {icon} {kind}: {len(evs)}")
        for ev in evs[-3:]:
            print(f"      tick {ev.tick}: {ev.note}")


def cmd_spontaneous(s: Session):
    event = s.generator.spontaneous(s.memory)
    if event is None:
        if len(s.memory) < 5:
            print("  Memory too small (<5 entries) для spontaneous detection.")
        else:
            print("  No strong resonance — no past pattern stands out z > 2σ.")
        return
    print(f"  ↺ Spontaneous resonance: {event.note}")
    print(f"     R={event.coherence:.2f}  D={event.distinctness:.2f}")


def cmd_rollout(s: Session, args):
    if not args:
        print("  Usage: :rollout <text>")
        return
    text = " ".join(args)
    static_adapter = PhaseTextAdapter(n_channels=s.config.n_input_channels, seed=s.config.seed)
    hyp_input = static_adapter.encode(text)
    time_phases = s.time_waves.phases()
    feedback_phases = np.zeros(s.config.n_feedback_channels)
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


def cmd_save(s: Session, args):
    if not args:
        print("  Usage: :save <directory>")
        return
    path = Path(args[0])
    try:
        s.save(path)
        print(f"  ✓ Saved session к {path}")
        print(f"     {len(s.memory)} memory entries, {len(s.events)} events, "
              f"{s.tick} ticks")
    except Exception as e:
        print(f"  ✗ Save failed: {e}")


def cmd_load(s: Session, args):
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
    s.process_text(test_phrase)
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
  :test          — auto-run test phrase + reconstruction
  :forget        — clear memory + reset resonator
  :help          — this help
  :quit / :q     — exit
""")


INTRO = """
═══════════════════════════════════════════════════════════════════════
  wave_engine — interactive demo
═══════════════════════════════════════════════════════════════════════

  Type text → channel phases → relational resonator. Memory accumulates
  per-word snapshots. Никаких magic strengths — только topology + relations.

  Quick try:
    you> calm relaxed peaceful
    you> :recall 5
    you> :state
"""


def render_event(event: EmissionEvent) -> None:
    icon = {'focus': '◉', 'recall': '↺', 'dissonance': '✗'}[event.kind]
    print(f"      {icon} [{event.kind}] {event.note}")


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
            elif cmd == "test":
                cmd_test(session)
            elif cmd == "forget":
                session.reset()
                print("  Reset.")
            else:
                print(f"  Unknown: :{cmd}. Type :help.")
            continue

        events = session.process_text(line)
        for ev in events:
            render_event(ev)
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
