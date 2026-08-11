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

    # ⊙ ГРАНИЦА ОРГАНА, ЗАКРЕПЛЁННАЯ ЗАМЕРОМ (08-11). Отбор идёт по `source == "audio"`, а НЕ по
    # наличию `cochlear_phases` ⇒ прочитанное и сказанное сюда не попадают, даже когда у них есть
    # «как это звучит» (у книги оно появилось 08-11). Это НЕ дефект: реплей закрепляет
    # АКУСТИЧЕСКИЙ паттерн, у которого другого носителя нет, а у текста носитель — семантические
    # фазы; переигрывать синтезированное из IPA псевдо-аудио значило бы закреплять синтетику.
    # ⚠ Строка держит границу от размывания: расширить фильтр на `kind == "sentence"` — соблазн.
    # ⚠ ПОДСУДИМОГО ЗАВОДИМ САМИ: без текстового снимка со звуком гейт напечатал бы «0 из 0» —
    # пустой тракт читается как здоровье. Кладём ровно то, что делает `ingest_book` после 08-11.
    _coch = rt._cortical_text_adapter.encode("проверочная фраза со звуком")
    rt.substrate.phase_memory.add(
        np.asarray(rt.substrate.phase_memory._snapshots[0].phases, dtype=float),
        ts=float(rt.loop.ts) + 1.0, merge=False,
        context={"text": "проверочная фраза со звуком", "source": "probe:text",
                 "kind": "sentence",
                 "cochlear_phases": [float(p) for p in np.asarray(_coch, dtype=float)]},
    )
    _txt = [s for s in rt.substrate.phase_memory._snapshots
            if (s.context or {}).get("kind") == "sentence"
            and (s.context or {}).get("cochlear_phases")]
    _w = cort.W_in.copy()
    _res = replay_phonemic(cort, rt.substrate.phase_memory, phonemic_slots=(0, 21),
                           n_replays=8, replay_ticks=4, rng=np.random.default_rng(1))
    _txt_replayed = sum(1 for s in _txt if (s.context or {}).get("replay_count"))
    print(f"   текст со звуком НЕ реплеится:  {_txt_replayed} из {len(_txt)}  "
          f"{_ok(_txt_replayed == 0)}   (реплей берёт source=audio, не kind=sentence)")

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

    print("\n=== 7. streaming auto-capture — a frame stream segments into events ===")
    rt2 = Runtime(auto_load=False)
    ft = np.linspace(0, 0.093, 2048, endpoint=False)  # 2048-sample frames, live-mic size
    silence = np.zeros(2048)
    sound = np.sin(2 * np.pi * 600 * ft)

    def _n_audio():
        return sum(1 for s in rt2.substrate.phase_memory._snapshots
                   if (s.context or {}).get("source") == "audio")

    n0 = _n_audio()
    # 20 silence (learn background) + 5 sound (an event) + 3 silence (offset)
    stream = [silence] * 20 + [sound] * 5 + [silence] * 3
    flags = [rt2.feed_audio(fr, streaming=True)["stored_memory"] for fr in stream]
    stored = _n_audio() - n0
    print(f"   {len(stream)} frames (20 silence+5 sound+3 silence) → "
          f"events stored: {stored}  {_ok(stored == 1)}  (one event, not per-frame)")
    print(f"   stored on the offset, not mid-sound: {_ok(flags.index(True) >= 25 if True in flags else False)}")
    n1 = _n_audio()
    for _ in range(30):
        rt2.feed_audio(silence, streaming=True)
    print(f"   silence-only stream stores nothing: {_ok(_n_audio() == n1)}")

    print("\n=== 8. offset hysteresis — a brief gap doesn't split a sound ===")
    rt3 = Runtime(auto_load=False)

    def _n3():
        return sum(1 for s in rt3.substrate.phase_memory._snapshots
                   if (s.context or {}).get("source") == "audio")
    n0 = _n3()
    # warmup + sound + 2-frame gap (< hysteresis 3) + more sound + 3-frame offset
    stream = ([silence] * 20 + [sound] * 3 + [silence] * 2
              + [sound] * 3 + [silence] * 3)
    for fr in stream:
        rt3.feed_audio(fr, streaming=True)
    print(f"   sound + 2-gap + sound + offset → events: {_n3() - n0}  "
          f"{_ok(_n3() - n0 == 1)}  (the gap is tolerated, stays one event)")

    print("\n=== 9. repeat de-dup — an identical repeat reinforces, not duplicates ===")
    rt4 = Runtime(auto_load=False)
    for wav in sounds.values():
        rt4.feed_audio(wav, store_memory=True)
    pm4 = rt4.substrate.phase_memory._snapshots
    n_before = sum(1 for s in pm4 if (s.context or {}).get("source") == "audio")
    print(f"   4 distinct sounds stored (no false de-dup): {n_before}  "
          f"{_ok(n_before == 4)}")
    w_idx = next(i for i, s in enumerate(pm4)
                 if (s.context or {}).get("source") == "audio")
    w_before = float(pm4[w_idx].weight)
    res = rt4.feed_audio(sounds["whistle2500"], store_memory=True)  # identical repeat
    n_after = sum(1 for s in rt4.substrate.phase_memory._snapshots
                  if (s.context or {}).get("source") == "audio")
    w_after = float(rt4.substrate.phase_memory._snapshots[w_idx].weight)
    print(f"   identical repeat → no new snap: {n_before}→{n_after}  "
          f"{_ok(n_after == n_before)}, stored_memory={res['stored_memory']}")
    print(f"   matched memory reinforced: weight {w_before}→{w_after}  "
          f"{_ok(w_after > w_before)}")

    print("\n=== 10. conditioning — a recognised sound re-awakens its felt valence ===")
    # Use timbrally-distinct broadband sounds (a low hum + noise — proven distinct
    # in §1). Pure mid/high tones are NOT robustly distinct under the coarse 21-band
    # timbral metric (300–7000 Hz all ≈1.0), so recall/conditioning is for «how it
    # sounded» textures, not pitch — see the module docstring.
    rtc = Runtime(auto_load=False)
    specials = {
        "pleasant": (sounds["hum150"], 0.8),       # heard while feeling good
        "unpleasant": (sounds["rain_noise"], -0.7),  # heard while feeling bad
    }
    for name, (wav, v) in specials.items():
        rtc.substrate.felt[0] = v
        rtc.feed_audio(wav, store_memory=True)
    n_sp = sum(1 for s in rtc.substrate.phase_memory._snapshots
               if (s.context or {}).get("source") == "audio")
    print(f"   2 distinct sounds stored (no collision): {n_sp}  {_ok(n_sp == 2)}")
    rtc.substrate.felt[0] = 0.0            # back to neutral
    for name, (wav, v) in specials.items():
        rtc.loop._pending_felt_valence = None
        rtc.feed_audio(wav, store_memory=True)   # recognised → conditions
        cond = rtc.loop._pending_felt_valence
        sign_ok = cond is not None and cond != 0.0 and (cond > 0) == (v > 0)
        print(f"   re-hear {name:10} (stored v={v:+.1f}) → conditioned "
              f"valence={cond:+.3f}  {_ok(sign_ok)}")

    print("\n=== 11. temporal — a sound and its time-reverse are kept distinct ===")
    # Two sounds with the SAME average spectrum but reversed time-order: whole-
    # signal proximity = 1.0 (would merge them as a duplicate); the per-frame
    # energy-evolution metric tells them apart, so the reverse stores separately.
    def _two_tone(f1, f2, dur=0.4):
        ht = np.linspace(0, dur / 2, int(22050 * dur / 2), endpoint=False)
        return np.concatenate([np.sin(2 * np.pi * f1 * ht), np.sin(2 * np.pi * f2 * ht)])
    rtt = Runtime(auto_load=False)
    A = _two_tone(440, 2500)
    B = _two_tone(2500, 440)             # same avg spectrum, reversed in time
    rtt.feed_audio(A, store_memory=True)
    rtt.feed_audio(sounds["hum150"], store_memory=True)  # a 2nd distinct sound
    n_b = sum(1 for s in rtt.substrate.phase_memory._snapshots
              if (s.context or {}).get("source") == "audio")
    rtt.feed_audio(B, store_memory=True)   # the time-reverse of A
    n_a = sum(1 for s in rtt.substrate.phase_memory._snapshots
              if (s.context or {}).get("source") == "audio")
    print(f"   reversed sound kept distinct (not merged as a dup): {n_b}→{n_a}  "
          f"{_ok(n_a == n_b + 1)}  (whole-signal would have merged it)")

    print("\n=== 12. UI — a heard sound is a visible memory (timeline label) ===")
    # The memory timeline keys on context['text']; a heard sound now carries a
    # felt-toned label, so sounds surface as memories instead of an internal trace.
    rtu = Runtime(auto_load=False)
    rtu.substrate.felt[0] = 0.6
    rtu.feed_audio(np.sin(2 * np.pi * 2500 * t), store_memory=True)
    ep = next((s for s in rtu.substrate.phase_memory._snapshots
               if (s.context or {}).get("source") == "audio"), None)
    label = (ep.context or {}).get("text", "") if ep else ""
    print(f"   episode carries a timeline label: {_ok(bool(label))}  ({label!r})")
    print(f"   label is felt-toned (good→приятный): {_ok('приятный' in label)}")


if __name__ == "__main__":
    main()
