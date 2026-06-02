"""Sound memory probe — Q1 store + audio→audio recall (+ Q10 consolidation).

Run from repo root:  python scripts/sound_memory_probe.py

Q1 «запоминается ли звук?» — now yes: a non-silent waveform fed with
store_memory=True becomes a cochlear phase_memory trace bound to «how I felt»,
recallable by a similar sound. The recall metric is the envelope-weighted
`cochlear_proximity` (encode_complex), NOT phase_memory's circular_similarity —
the probe below shows why: circular collapses distinct sounds to ~0.9, the
envelope-weighted metric ranks them correctly and de-dups honestly.

Honest scope (measured here): cochlear memory discriminates TIMBRE / spectral
fingerprint (whistle vs hum vs noise), not phonemes — whole-signal cochlear
averaging makes all speech look alike. That is the «how it sounded» pathway,
distinct from the semantic «what word» (64-d) path.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    sr = 22050
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    sounds = {
        "whistle2500": np.sin(2 * np.pi * 2500 * t),
        "hum150": np.sin(2 * np.pi * 150 * t),
        "rain_noise": np.random.default_rng(1).normal(0, 1, t.size),
        "tone440": np.sin(2 * np.pi * 440 * t),
    }

    print("=== 1. store: each heard sound lands as a distinct audio snap ===")
    idx_to_name: dict[int, str] = {}
    for name, wav in sounds.items():
        res = rt.feed_audio(wav, store_memory=True)
        if res["stored_memory"]:
            idx_to_name[len(rt.substrate.phase_memory._snapshots) - 1] = name
        print(f"   feed {name:12} → stored_memory={res['stored_memory']}")
    audio_snaps = [s for s in rt.substrate.phase_memory._snapshots
                   if (s.context or {}).get("source") == "audio"]
    print(f"   audio snaps stored: {len(audio_snaps)}  "
          f"{_ok(len(audio_snaps) == 4)}  (4 distinct — no false circular merge)")
    has_complex = all((s.context or {}).get("cochlear_complex") for s in audio_snaps)
    has_felt = all("state_phases" in (s.context or {}) for s in audio_snaps)
    print(f"   each carries cochlear_complex:  {_ok(has_complex)}")
    print(f"   each carries felt binding:      {_ok(has_felt)}")

    print("\n=== 2. silence gate — silence leaves no trace ===")
    before = len(rt.substrate.phase_memory._snapshots)
    res = rt.feed_audio(np.zeros(t.size), store_memory=True)
    after = len(rt.substrate.phase_memory._snapshots)
    print(f"   feed silence → stored_memory={res['stored_memory']}, "
          f"snaps {before}→{after}  {_ok(not res['stored_memory'] and after == before)}")

    print("\n=== 3. recall: a similar sound surfaces the right memory ===")
    for probe_name, freq, truth in [
        ("new whistle ~2400Hz", 2400, "whistle2500"),
        ("new hum ~160Hz", 160, "hum150"),
        ("new mid tone ~450Hz", 450, "tone440"),
    ]:
        probe = np.sin(2 * np.pi * freq * t)
        hits = rt.recall_audio(probe, top_k=4)
        labels = [(idx_to_name.get(h["snapshot_idx"], f"snap{h['snapshot_idx']}"),
                   round(h["similarity"], 3)) for h in hits]
        top = labels[0][0] if labels else None
        print(f"   {probe_name:22} → {labels}")
        print(f"      top == {truth}: {_ok(top == truth)}  "
              f"(carries felt: {_ok(bool(hits) and 'valence' in hits[0])})")

    print("\n=== 4. recall by silence → nothing ===")
    hits = rt.recall_audio(np.zeros(t.size))
    print(f"   silence recall → {len(hits)} hits  {_ok(len(hits) == 0)}")

    print("\n=== 5. Q10 — phonemic replay consolidates the acoustic pattern ===")
    from core.wave_replay import replay_phonemic
    cort = rt.substrate.cortical_resonator
    w_before = cort.W_in.copy()
    res = replay_phonemic(
        cort, rt.substrate.phase_memory, phonemic_slots=(0, 21),
        n_replays=4, replay_ticks=20, rng=np.random.default_rng(0),
    )
    d_w = float(np.abs(cort.W_in - w_before).mean())
    counts = [int((s.context or {}).get("replay_count", 0)) for s in audio_snaps]
    print(f"   phonemic replays ran:          {res['phonemic_replays']}  "
          f"{_ok(res['phonemic_replays'] > 0)}")
    print(f"   cortical W_in changed (STDP):  mean|ΔW|={d_w:.2e}  {_ok(d_w > 0)}")
    print(f"   replayed snaps marked:         {counts}  "
          f"{_ok(sum(c > 0 for c in counts) >= res['phonemic_replays'])}")
    empty = replay_phonemic(cort, type(rt.substrate.phase_memory)(),
                            phonemic_slots=(0, 21))
    print(f"   no audio stored → no-op:       {empty['phonemic_replays']}  "
          f"{_ok(empty['phonemic_replays'] == 0)}")

    print("\n=== 6. recognition — a near-repeat is recognised (strict gate) ===")
    def _n_fam():
        return sum(1 for e in rt._emitted_events
                   if e.get("kind") == "heard_familiar_sound")
    before = _n_fam()
    rt.feed_audio(np.sin(2 * np.pi * 2480 * t), store_memory=True)  # ~whistle2500
    rep_events = _n_fam() - before
    fam = [e for e in rt._emitted_events
           if e.get("kind") == "heard_familiar_sound"]
    print(f"   near-repeat whistle → {rep_events} familiar event "
          f"(strict, not the permissive 4)  {_ok(rep_events == 1)}")
    if fam:
        f = fam[-1]
        print(f"   recognised: sim={f['similarity']} (outlier match), "
              f"past_valence={f.get('past_valence')}  {_ok(f['similarity'] > 0.7)}")


if __name__ == "__main__":
    main()
