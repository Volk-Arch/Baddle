"""radio_probe — does the substrate EAT a real continuous sound stream (radio), or choke?

«Дешёвые связи с реальностью»: the substrate hears a continuous stream the way the live mic does
(`feed_audio(streaming=True)`, chunk after chunk as the mic WebSocket sends them) — a FLOW, not
pre-cut clips. This drives
that real path on a reproducible synthetic «radio» (a chord = music, modulated noise = speech, white
noise = control) and checks the paradigm holds on a real stream:

  A. SEGMENT  — the VAD carves sound EVENTS out of the continuous flow (music, then speech) — events
                are born from the stream itself, not handed in pre-cut.
  B. TIMBRE   — music and speech land as DIFFERENT timbres (cochlear signature) — a repeat of the SAME
                tune resembles its first hearing MORE than music resembles speech.
  C. RECOGNISE— the tune played AGAIN is recognised (`heard_familiar_sound`) — «я это уже слышал».
  D. CONTROL  — white noise does NOT masquerade as the known tune (no false-familiar), the way a
                random walk doesn't resonate as a market regime.

A real recording works too: `python scripts/radio_probe.py path/to/radio.wav` streams the file instead.

Run:  python scripts/radio_probe.py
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

from process.radio import COCHLEAR_SR, STREAM_CHUNK, load_audio

SR = COCHLEAR_SR


def stream_into_ear(rt, samples) -> int:
    """Play a mono waveform (at the cochlear sr) into the substrate's ear EXACTLY as the live mic
    WebSocket does — a continuous run of small chunks through `rt.ear.feed_audio(streaming=True)`. The
    cochlea hears the spectral evolution in real time; the VAD segments sound events out of the FLOW.
    Returns how many chunks were fed. (The live, real-time-paced feeder is `process.radio.RadioFeed`;
    the probe plays as fast as the ear takes it.)"""
    samples = np.asarray(samples, dtype=np.float32)
    fed = 0
    for i in range(0, len(samples), STREAM_CHUNK):
        rt.ear.feed_audio(samples[i:i + STREAM_CHUNK], streaming=True)
        fed += 1
    return fed


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _norm(x, rms=0.3):
    x = np.asarray(x, dtype=np.float32)
    cur = float(np.sqrt(np.mean(x ** 2))) or 1.0
    return (x * (rms / cur)).astype(np.float32)


def _chord(freqs, dur):
    """A harmonic timbre (music) — sum of sines, narrow spectral peaks."""
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    return _norm(y)


def _speech(dur, seed=1):
    """Speech-like — broadband noise amplitude-modulated at a syllable rate, formant-ish band tilt.
    Broad spectrum, unlike the chord's narrow peaks → a different cochlear timbre."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    n = rng.standard_normal(t.shape)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)        # ~4 Hz syllables
    tilt = np.sin(2 * np.pi * 700 * t) * 0.4 + 1.0       # crude formant emphasis
    return _norm(n * env * tilt)


def _noise(dur, seed=2):
    rng = np.random.default_rng(seed)
    return _norm(rng.standard_normal(int(dur * SR)))


def _sil(dur):
    return np.zeros(int(dur * SR), dtype=np.float32)


def _audio_eps(rt):
    return [s for s in rt.substrate.phase_memory._snapshots
            if (getattr(s, "context", {}) or {}).get("source") == "audio"]


def main() -> None:
    from api.runtime import Runtime

    rt = Runtime(auto_load=False)

    # capture recognition events
    fam = []
    _orig_emit = rt._emit_event

    def _cap(kind, payload=None):
        if kind == "heard_familiar_sound":
            fam.append(payload)
        return _orig_emit(kind, payload)
    rt._emit_event = _cap

    # ── real file path? stream it and report what surfaced ──
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        wav = load_audio(sys.argv[1])
        print(f"=== streaming real file {sys.argv[1]!r} ({len(wav)/SR:.1f}s) ===")
        stream_into_ear(rt, wav)
        print(f"   sound events stored: {len(_audio_eps(rt))}   recognitions: {len(fam)}")
        return

    tune = _chord([220.0, 277.18, 329.63], 2.5)   # A-major-ish — the «song»
    jingle = _chord([392.0, 493.88, 587.33], 1.5)  # a different chord
    speech = _speech(2.5)
    noise = _noise(2.5)
    sil = _sil(0.7)

    fails = []

    # ── A. the VAD carves events from the continuous flow ──
    print("=== A. continuous stream → VAD segments sound events ===")
    stream_into_ear(rt, np.concatenate([sil, tune, sil, speech, sil]))
    eps = len(_audio_eps(rt))
    print(f"   events carved from the flow: {eps}   {_ok(eps >= 2)}  (tune + speech)")
    if eps < 2:
        fails.append("A: VAD didn't segment ≥2 events out of the stream")

    # ── B. timbre — music vs speech distinct; a repeat resembles MORE ──
    print("\n=== B. timbre — music ≠ speech, a repeat is closer ===")
    from process.sound_memory import sound_signature, sound_resemblance
    sig_tune = sound_signature(rt._cochlear_adapter.hear(tune))
    sig_tune2 = sound_signature(rt._cochlear_adapter.hear(_chord([220.0, 277.18, 329.63], 2.5)))
    sig_speech = sound_signature(rt._cochlear_adapter.hear(speech))
    rep = sound_resemblance(sig_tune, sig_tune2)        # same tune again
    cross = sound_resemblance(sig_tune, sig_speech)     # music vs speech
    print(f"   resemblance  tune↔tune-repeat={rep:.3f}  vs  tune↔speech={cross:.3f}   {_ok(rep > cross)}")
    if not rep > cross:
        fails.append(f"B: timbre not discriminated (repeat {rep:.3f} ≤ cross {cross:.3f})")

    # ── C. recognition — the tune again is familiar ──
    print("\n=== C. recognition — the tune returns → familiar ===")
    fam_before = len(fam)
    stream_into_ear(rt, np.concatenate([tune, sil, jingle, sil]))
    recognised = len(fam) > fam_before
    print(f"   tune replayed → heard_familiar events: {len(fam) - fam_before}   {_ok(recognised)}")
    if not recognised:
        fails.append("C: a repeated tune was NOT recognised")

    # ── D. control — noise doesn't fake familiarity with the tune ──
    print("\n=== D. control — white noise is not the tune ===")
    sig_noise = sound_signature(rt._cochlear_adapter.hear(noise))
    n_cross = sound_resemblance(sig_tune, sig_noise)
    print(f"   resemblance tune↔noise={n_cross:.3f}  vs  tune-repeat={rep:.3f}   {_ok(n_cross < rep)}")
    if not n_cross < rep:
        fails.append(f"D: noise resembles the tune as much as a real repeat ({n_cross:.3f})")

    print(f"\n   total sound episodes stored: {len(_audio_eps(rt))}")
    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the substrate doesn't cleanly eat a real sound stream:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — events segment from the FLOW, timbres separate, repeats are recognised, noise")
    print("  doesn't fake it. The ear eats a real continuous stream; radio is a real world to learn from.")


if __name__ == "__main__":
    main()
