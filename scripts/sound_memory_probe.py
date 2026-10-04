"""Sound memory probe — Q1 store + recognition of a returning sound.

Run from repo root:  python scripts/sound_memory_probe.py

Q1 «запоминается ли звук?» — now yes: a non-silent waveform fed with
store_memory=True becomes a heard episode of the hippocampus — a cochlear trace bound to «how I felt»,
recognised when a similar sound returns. The resemblance metric is the envelope-weighted
`cochlear_proximity` (encode_complex), NOT the circular similarity of phases —
circular collapses distinct sounds to ~0.9, the envelope-weighted metric ranks them correctly and de-dups honestly.
The probe reads the organ from outside: its events and its bundle (`Hippocampus.to_dict`).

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


def _heard(rt) -> list:
    """Heard episodes as the bundle carries them."""
    return [e for e in rt.substrate.hippocampus.to_dict()["episodes"] if e["kind"] == "sound"]


def main() -> None:
    import queue
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    heard_out = queue.Queue()
    rt._event_subscribers.append(heard_out)            # события организма — снаружи, как их слышит интерфейс
    events: list = []

    def _drain():
        while not heard_out.empty():
            events.append(heard_out.get())
    sr = 22050
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    sounds = {
        "whistle2500": np.sin(2 * np.pi * 2500 * t),
        "hum150": np.sin(2 * np.pi * 150 * t),
        "rain_noise": np.random.default_rng(1).normal(0, 1, t.size),
        "tone440": np.sin(2 * np.pi * 440 * t),
    }

    print("=== 1. store: each heard sound lands as a distinct audio snap ===")
    for name, wav in sounds.items():
        res = rt.ear.feed_audio(wav, store_memory=True)
        print(f"   feed {name:12} → stored_memory={res['stored_memory']}")
    audio_snaps = _heard(rt)
    print(f"   heard episodes: {len(audio_snaps)}  "
          f"{_ok(len(audio_snaps) == 4)}  (4 distinct — no false circular merge)")
    has_complex = all(e["trace"]["complex"] for e in audio_snaps)
    print(f"   each carries its cochlear trace:  {_ok(has_complex)}")

    print("\n=== 2. silence gate — silence leaves no trace ===")
    before = len(_heard(rt))
    res = rt.ear.feed_audio(np.zeros(t.size), store_memory=True)
    after = len(_heard(rt))
    print(f"   feed silence → stored_memory={res['stored_memory']}, "
          f"snaps {before}→{after}  {_ok(not res['stored_memory'] and after == before)}")

    print("\n=== 4. recognition — a near-repeat is recognised (strict gate) ===")
    def _n_fam():
        _drain()
        return sum(1 for e in events if e.get("kind") == "heard_familiar_sound")
    before = _n_fam()
    rt.ear.feed_audio(np.sin(2 * np.pi * 2480 * t), store_memory=True)  # ~whistle2500
    rep_events = _n_fam() - before
    fam = [e for e in events if e.get("kind") == "heard_familiar_sound"]
    print(f"   near-repeat whistle → {rep_events} familiar event "
          f"(strict, not the permissive 4)  {_ok(rep_events == 1)}")
    if fam:
        f = fam[-1]
        print(f"   recognised: sim={f['similarity']} (outlier match), "
              f"past_valence={f.get('past_valence')}  {_ok(f['similarity'] > 0.7)}")

    print("\n=== 5. streaming auto-capture — a frame stream segments into events ===")
    rt2 = Runtime(auto_load=False)
    ft = np.linspace(0, 0.093, 2048, endpoint=False)  # 2048-sample frames, live-mic size
    silence = np.zeros(2048)
    sound = np.sin(2 * np.pi * 600 * ft)
    # ⊗ затишье орган мерит СЕКУНДАМИ мира (`_OFFSET_QUIET_S`), а проба отсчитывала кадры: три кадра по 2048
    #   сэмплов — 0.279 с, на волос меньше бара, и событие не кончалось ни разу. Число кадров спрашивается
    #   у самого органа, а не назначается здесь
    from memory.sound import _OFFSET_QUIET_S
    _SR = float(rt2._cochlear_adapter.sr)
    OFFSET_FRAMES = int(np.ceil(_OFFSET_QUIET_S * _SR / 2048))     # столько кадров тишины = затихание

    def _n_audio():
        return len(_heard(rt2))

    n0 = _n_audio()
    # 20 silence (learn background) + 5 sound (an event) + 3 silence (offset)
    stream = [silence] * 20 + [sound] * 5 + [silence] * OFFSET_FRAMES
    flags = [rt2.ear.feed_audio(fr, streaming=True)["stored_memory"] for fr in stream]
    stored = _n_audio() - n0
    print(f"   {len(stream)} frames (20 silence+5 sound+{OFFSET_FRAMES} silence) → "
          f"events stored: {stored}  {_ok(stored == 1)}  (one event, not per-frame)")
    print(f"   stored on the offset, not mid-sound: {_ok(flags.index(True) >= 25 if True in flags else False)}")
    n1 = _n_audio()
    for _ in range(30):
        rt2.ear.feed_audio(silence, streaming=True)
    print(f"   silence-only stream stores nothing: {_ok(_n_audio() == n1)}")

    print("\n=== 6. offset hysteresis — a brief gap doesn't split a sound ===")
    rt3 = Runtime(auto_load=False)

    def _n3():
        return len(_heard(rt3))
    n0 = _n3()
    # warmup + sound + gap shorter than the hysteresis + more sound + a real offset
    stream = ([silence] * 20 + [sound] * 3 + [silence] * (OFFSET_FRAMES - 1)
              + [sound] * 3 + [silence] * OFFSET_FRAMES)
    for fr in stream:
        rt3.ear.feed_audio(fr, streaming=True)
    print(f"   sound + {OFFSET_FRAMES - 1}-gap + sound + offset → events: {_n3() - n0}  "
          f"{_ok(_n3() - n0 == 1)}  (the gap is tolerated, stays one event)")

    print("\n=== 7. repeat de-dup — an identical repeat reinforces, not duplicates ===")
    rt4 = Runtime(auto_load=False)
    for wav in sounds.values():
        rt4.ear.feed_audio(wav, store_memory=True)
    n_before = len(_heard(rt4))
    print(f"   4 distinct sounds stored (no false de-dup): {n_before}  "
          f"{_ok(n_before == 4)}")
    w_before = float(_heard(rt4)[0]["weight"])                          # the whistle — heard first
    res = rt4.ear.feed_audio(sounds["whistle2500"], store_memory=True)  # identical repeat
    n_after = len(_heard(rt4))
    w_after = float(_heard(rt4)[0]["weight"])
    print(f"   identical repeat → no new snap: {n_before}→{n_after}  "
          f"{_ok(n_after == n_before)}, stored_memory={res['stored_memory']}")
    print(f"   matched memory reinforced: weight {w_before}→{w_after}  "
          f"{_ok(w_after > w_before)}")

    print("\n=== 9. temporal — a sound and its time-reverse are kept distinct ===")
    # Two sounds with the SAME average spectrum but reversed time-order: whole-
    # signal proximity = 1.0 (would merge them as a duplicate); the per-frame
    # energy-evolution metric tells them apart, so the reverse stores separately.
    def _two_tone(f1, f2, dur=0.4):
        ht = np.linspace(0, dur / 2, int(22050 * dur / 2), endpoint=False)
        return np.concatenate([np.sin(2 * np.pi * f1 * ht), np.sin(2 * np.pi * f2 * ht)])
    rtt = Runtime(auto_load=False)
    A = _two_tone(440, 2500)
    B = _two_tone(2500, 440)             # same avg spectrum, reversed in time
    rtt.ear.feed_audio(A, store_memory=True)
    rtt.ear.feed_audio(sounds["hum150"], store_memory=True)  # a 2nd distinct sound
    n_b = len(_heard(rtt))
    rtt.ear.feed_audio(B, store_memory=True)   # the time-reverse of A
    n_a = len(_heard(rtt))
    print(f"   reversed sound kept distinct (not merged as a dup): {n_b}→{n_a}  "
          f"{_ok(n_a == n_b + 1)}  (whole-signal would have merged it)")


if __name__ == "__main__":
    main()
