"""persistence_test.py — verify save/load round-trip preserves state.

Build session → process text → save → modify → load → verify identical.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import numpy as np

from demo import Session
from config import Configuration


def test_round_trip():
    """Full session save/load — все arrays + meta + memory + events."""
    print("=== Persistence round-trip test ===\n")

    # Build session, process text
    print("1. Building session + processing text...")
    s1 = Session(seed=42)
    s1.process_text("calm relaxed peaceful breathing", verbose=False)
    s1.process_text("excited engaged active", verbose=False)
    print(f"   memory: {len(s1.memory)} entries")
    print(f"   events: {len(s1.events)}")
    print(f"   tick: {s1.tick}")
    print(f"   R={s1.resonator.coherence():.3f}  D={s1.resonator.distinctness():.3f}")

    # Snapshot state for comparison
    phases_before = s1.resonator.phases.copy()
    W_in_before = s1.resonator.W_in.copy()
    W_int_before = s1.resonator.W_internal.copy()
    intrinsic_before = s1.resonator.intrinsic_velocity.copy()
    is_e_before = s1.resonator.is_excitatory.copy()
    locality_before = s1.resonator.locality_mask.copy()
    coh_before = s1.resonator.coherence()
    memory_words_before = [e.word for e in s1.memory.entries]
    memory_phases_before = np.array([e.phases_snapshot for e in s1.memory.entries])
    events_before = [(e.tick, e.kind) for e in s1.events]
    time_before = s1.time_waves.t_seconds
    gen_tick_before = s1.generator.tick_count

    # Save
    print("\n2. Saving к temp directory...")
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / 'session_state'
        s1.save(save_path)
        print(f"   saved to {save_path}")
        print(f"   files: {sorted([p.name for p in save_path.iterdir()])}")

        # Build fresh session, load
        print("\n3. Building fresh session + loading...")
        s2 = Session(seed=999)  # different seed initially
        s2.load(save_path)
        print(f"   loaded — memory: {len(s2.memory)}, events: {len(s2.events)}, "
              f"tick: {s2.tick}")

        # Verify equality
        print("\n4. Verifying round-trip preservation...")
        results = []

        results.append(('phases', np.allclose(s2.resonator.phases, phases_before)))
        results.append(('W_in', np.allclose(s2.resonator.W_in, W_in_before)))
        results.append(('W_internal', np.allclose(s2.resonator.W_internal, W_int_before)))
        results.append(('intrinsic_velocity',
                        np.allclose(s2.resonator.intrinsic_velocity, intrinsic_before)))
        results.append(('is_excitatory',
                        np.array_equal(s2.resonator.is_excitatory, is_e_before)))
        results.append(('locality_mask',
                        np.allclose(s2.resonator.locality_mask, locality_before)))
        results.append(('coherence',
                        abs(s2.resonator.coherence() - coh_before) < 1e-9))
        results.append(('memory_words',
                        [e.word for e in s2.memory.entries] == memory_words_before))
        results.append(('memory_phases',
                        np.allclose(np.array([e.phases_snapshot for e in s2.memory.entries]),
                                    memory_phases_before)))
        results.append(('events',
                        [(e.tick, e.kind) for e in s2.events] == events_before))
        results.append(('time_waves',
                        abs(s2.time_waves.t_seconds - time_before) < 1e-9))
        results.append(('generator_tick',
                        s2.generator.tick_count == gen_tick_before))

        for name, passed in results:
            mark = '✅' if passed else '❌'
            print(f"   {mark} {name}")

        all_pass = all(p for _, p in results)

        # Process more text after load — should continue dynamics seamlessly
        print("\n5. Continuing after load...")
        s2.process_text("walking outside", verbose=False)
        print(f"   memory: {len(s2.memory)} (was {len(memory_words_before)})")
        print(f"   tick: {s2.tick} (was {gen_tick_before})")
        print(f"   R={s2.resonator.coherence():.3f}")

        return all_pass


def test_config_save_load():
    """Configuration round-trip."""
    print("\n=== Configuration save/load ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / 'config.json'
        c1 = Configuration(n_units=128, excitatory_ratio=0.75, seed=99)
        c1.save(config_path)
        c2 = Configuration.load(config_path)
        match = (c1.n_units == c2.n_units
                 and c1.excitatory_ratio == c2.excitatory_ratio
                 and c1.seed == c2.seed
                 and c1.n_channels == c2.n_channels)
        print(f"   {'✅' if match else '❌'} Config round-trip "
              f"(n_units={c2.n_units}, n_channels={c2.n_channels})")
        return match


def main():
    print("Persistence layer tests\n")
    a = test_round_trip()
    b = test_config_save_load()
    print(f"\n=== Summary ===")
    print(f"  {'✅' if a else '❌'} Session round-trip")
    print(f"  {'✅' if b else '❌'} Configuration round-trip")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
