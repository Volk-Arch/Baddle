"""generator_test.py — behavioral validation для WaveGenerator.

Тесты:
    1. Rollout не mutates actual state (snapshot/restore correct)
    2. Emission appears на стабильных focus moments
    3. Spontaneous fires только на strong resonance (z > 2)
    4. Anti-duplicate prevents nearby emissions
    5. Dissonance detection на резкое coherence drop
"""
from __future__ import annotations

import sys
import numpy as np

from core import RelationalResonator, TimeWaves
from generator import WaveGenerator
from memory import PhaseMemory


N_UNITS = 64
N_CHANNELS = 24


def test_1_rollout_preserves_state():
    """Rollout snapshot/restore — actual state не меняется."""
    print("\n=== Test 1: rollout preserves state ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    g = WaveGenerator(r)

    # Run some ticks first
    for tick in range(50):
        ch = np.full(N_CHANNELS, 0.1 * tick % (2 * np.pi))
        r.step(ch)
        g.observe()

    # Snapshot state references
    phases_before = r.phases.copy()
    W_in_before = r.W_in.copy()
    W_int_before = r.W_internal.copy()
    coh_before = r.coherence()

    # Rollout с different input
    hypothetical = np.full(N_CHANNELS, 1.5)
    result = g.rollout(100, hypothetical)

    # Verify state restored exactly
    phases_match = np.allclose(r.phases, phases_before)
    W_in_match = np.allclose(r.W_in, W_in_before)
    W_int_match = np.allclose(r.W_internal, W_int_before)
    coh_match = abs(r.coherence() - coh_before) < 1e-9

    print(f"  Phases restored: {'YES' if phases_match else 'NO'}")
    print(f"  W_in restored:   {'YES' if W_in_match else 'NO'}")
    print(f"  W_int restored:  {'YES' if W_int_match else 'NO'}")
    print(f"  Coherence restored: {'YES' if coh_match else 'NO'}")
    print(f"  Rollout final R: {result['final_coherence']:.3f} "
          f"(actual remains {r.coherence():.3f})")
    return all([phases_match, W_in_match, W_int_match, coh_match])


def test_2_emission_on_stable_focus():
    """Emission fires когда coherence stable + above quartile."""
    print("\n=== Test 2: emission on stable focus ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    g = WaveGenerator(r, history_window=200, cooldown_ticks=10)

    events = []
    # Drive system с rotating input — should achieve some coherence levels
    for tick in range(2000):
        ch = np.full(N_CHANNELS, 0.05 * tick % (2 * np.pi))
        r.step(ch)
        ev = g.observe()
        if ev is not None:
            events.append(ev)

    print(f"  Total emissions: {len(events)}")
    by_kind = {}
    for ev in events:
        by_kind.setdefault(ev.kind, []).append(ev)
    for kind, evs in by_kind.items():
        print(f"    {kind}: {len(evs)} events")
        if evs:
            print(f"      first @ tick {evs[0].tick}: {evs[0].note}")
            print(f"      last  @ tick {evs[-1].tick}: {evs[-1].note}")
    return len(events) > 0


def test_3_spontaneous_resonance():
    """Spontaneous fires только на z > 2 outlier match."""
    print("\n=== Test 3: spontaneous resonance ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    g = WaveGenerator(r)
    mem = PhaseMemory()

    # Build memory с different phase patterns
    np.random.seed(42)
    for i, word in enumerate(['alpha', 'beta', 'gamma', 'delta', 'epsilon',
                                'zeta', 'eta', 'theta']):
        # Random distinct phase pattern per word
        target = np.random.uniform(0, 2 * np.pi, N_UNITS)
        mem.add(word, target, 0.5, 0.5, i)

    # Set resonator phases close к 'gamma' entry
    r.phases = mem.entries[2].phases_snapshot + np.random.uniform(-0.3, 0.3, N_UNITS)
    r.phases = r.phases % (2 * np.pi)

    event = g.spontaneous(mem)
    if event is not None:
        print(f"  ✓ Spontaneous fired: {event.note}")
        match_word = event.note.split('«')[1].split('»')[0]
        print(f"  Matched word: '{match_word}' (expected 'gamma')")
        return match_word == 'gamma'
    else:
        # Compute z-score manually для diagnostic
        all_matches = mem.recall(r.phases, top_k=len(mem))
        sims = np.array([s for s, _ in all_matches])
        rest = sims[1:]
        z = (sims[0] - rest.mean()) / (rest.std() + 1e-8)
        print(f"  ✗ No spontaneous (top z = {z:.2f}, threshold 2.0)")
        print(f"     top sim={sims[0]:.3f}, rest mean={rest.mean():.3f}, "
              f"std={rest.std():.3f}")
        return False


def test_4_anti_duplicate():
    """Generator не эмиттит повторно на тот же phase signature.

    Manually set generator's last_emit_signature, then put resonator
    in similar phases — observe() should NOT emit due к anti-duplicate guard.
    """
    print("\n=== Test 4: anti-duplicate ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    g = WaveGenerator(r, history_window=200, cooldown_ticks=5)

    # Build history (warmup quantile statistics)
    for tick in range(80):
        ch = np.full(N_CHANNELS, 0.05 * tick % (2 * np.pi))
        r.step(ch)
        g.observe()

    # Manually set last_emit_signature к current phases — simulates что
    # эмиссия только что произошла. Wait через cooldown.
    g.last_emit_signature = r.phases.copy()
    g.last_emit_tick = g.tick_count
    saved_phases = r.phases.copy()

    for _ in range(g.cooldown_ticks + 1):
        ch = np.zeros(N_CHANNELS)
        r.step(ch)

    # Restore phases ≈ same as last emit signature
    r.phases = saved_phases.copy() + np.random.uniform(-0.05, 0.05, N_UNITS)

    # Now observe — should be blocked by anti-duplicate (sim > 0.95)
    ev = g.observe()

    sim = PhaseMemory.circular_similarity(r.phases, g.last_emit_signature)
    print(f"  Phase similarity к last emit: {sim:.3f} (block threshold 0.95)")

    if ev is None:
        print("  ✓ Anti-duplicate works — no re-emission")
        return True
    else:
        print(f"  ✗ Re-emitted: {ev.kind} — {ev.note}")
        return False


def test_5_dissonance_detection():
    """Coherence sharply drops below recent 2σ → dissonance event.

    Inject synthetic high-R history, force resonator phases scrambled →
    observe() should detect drop. Tests mechanism precisely без зависимости
    от того, может ли система удержать high R organically.
    """
    print("\n=== Test 5: dissonance detection ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    g = WaveGenerator(r, history_window=200, cooldown_ticks=5)

    # Inject synthetic history с stable high R (90% sync)
    np.random.seed(123)
    for _ in range(60):
        g.coh_history.append(0.9 + np.random.normal(0, 0.02))
        g.dist_history.append(0.5)
        g.tick_count += 1

    # Diagnostic
    recent = list(g.coh_history)[-30:]
    print(f"  Injected history mean R: {np.mean(recent):.3f} std: {np.std(recent):.3f}")

    # Now scramble resonator phases → low actual coherence
    np.random.seed(99)
    r.phases = np.random.uniform(0, 2 * np.pi, N_UNITS)
    actual_R = r.coherence()
    print(f"  Actual scrambled R: {actual_R:.3f}")

    ev = g.observe()
    if ev and ev.kind == 'dissonance':
        print(f"  ✓ Dissonance detected: {ev.note}")
        return True
    else:
        recent = list(g.coh_history)[-30:]
        if np.std(recent) > 1e-6:
            z = (actual_R - np.mean(recent)) / np.std(recent)
            print(f"  ✗ No dissonance (z = {z:.2f}, threshold -2.0)")
        return False


def main():
    print("Wave Generator behavioral validation")
    print(f"N_UNITS={N_UNITS}, N_CHANNELS={N_CHANNELS}")

    results = {
        'rollout_preserves': test_1_rollout_preserves_state(),
        'emission_focus': test_2_emission_on_stable_focus(),
        'spontaneous_resonance': test_3_spontaneous_resonance(),
        'anti_duplicate': test_4_anti_duplicate(),
        'dissonance_detection': test_5_dissonance_detection(),
    }

    print("\n=== Summary ===")
    for name, passed in results.items():
        status = '✅' if passed else '❌' if passed is False else '—'
        print(f"  {status} {name}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
