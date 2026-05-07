"""demo_test.py — non-interactive smoke test of demo flow.

Verifies that adapter → resonator → memory pipeline functions:
    1. Type test phrase
    2. Check memory accumulates entries
    3. Test recall returns matches
    4. Test reverse-recall reconstruction quality
"""
from __future__ import annotations

import sys
import numpy as np

from demo import Session


def main():
    print("Smoke test wave_mvp_free demo flow")
    print("=" * 60)

    print("\nLoading session...")
    session = Session(seed=42)
    print(f"Initial state: R={session.resonator.coherence():.3f}, "
          f"D={session.resonator.distinctness():.3f}")

    # Test 1: Type calm phrase
    print("\n--- Test 1: calm phrase ---")
    test_phrase_1 = "calm relaxed peaceful breathing"
    print(f"Input: «{test_phrase_1}»")
    session.process_text(test_phrase_1, verbose=True)
    print(f"After: memory={len(session.memory)} entries, "
          f"R={session.resonator.coherence():.3f}, "
          f"D={session.resonator.distinctness():.3f}")

    # Test 2: Recall after calm
    print("\n--- Test 2: recall to current state ---")
    matches = session.memory.recall(session.resonator.phases, top_k=3)
    for i, (sim, e) in enumerate(matches, 1):
        print(f"  {i}. «{e.word}» similarity={sim:.3f}")

    # Test 3: Add excited phrase
    print("\n--- Test 3: add excited phrase ---")
    test_phrase_2 = "excited engaged active"
    print(f"Input: «{test_phrase_2}»")
    session.process_text(test_phrase_2, verbose=True)
    print(f"After: memory={len(session.memory)} entries, "
          f"R={session.resonator.coherence():.3f}, "
          f"D={session.resonator.distinctness():.3f}")

    # Test 4: Recall — should now lean toward excited
    print("\n--- Test 4: recall after adding excited (current state should match recent) ---")
    matches = session.memory.recall(session.resonator.phases, top_k=4)
    for i, (sim, e) in enumerate(matches, 1):
        print(f"  {i}. «{e.word}» similarity={sim:.3f}")

    # Test 5: Reverse recall — full sequence reconstruction
    print("\n--- Test 5: reverse recall (chronological) ---")
    rr = session.memory.reverse_recall(session.resonator.phases, n_steps=10)
    rr_words = [w for w, _, _ in rr]
    print(f"  Reconstructed: {' '.join(rr_words)}")
    print(f"  Original: calm relaxed peaceful breathing excited engaged active")
    original = "calm relaxed peaceful breathing excited engaged active".split()
    n_match = sum(1 for o, r in zip(original, rr_words) if o == r)
    print(f"  Match: {n_match}/{len(original)} ({100*n_match//len(original)}%)")

    # Test 6: State
    print("\n--- Test 6: final state ---")
    rs = session.resonator.relation_strength()
    print(f"  R: {session.resonator.coherence():.3f}")
    print(f"  D: {session.resonator.distinctness():.3f}")
    print(f"  ||W_in||: {rs['W_in_norm']:.2f}")
    print(f"  ||W_internal||: {rs['W_internal_norm']:.2f}")
    print(f"  Memory: {len(session.memory)} entries")

    # Test 7: Generate plot
    print("\n--- Test 7: generating plot ---")
    from demo import cmd_plot
    cmd_plot(session, 'demo_test.png')


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
