"""Does the cochlear front carry MEANING — or only «higher/lower tone»? (Igor 2026-07-14)

The learned-hearing design wants whole-word ATTRACTORS in belief_core: plant a word's
cochlear phase pattern as a node, then recognise a later utterance by settling to it.
That only works if the phase space the substrate hears in actually SEPARATES words.
Igor's objection, probe-first: «кохлея возможно вообще не несёт смысла, только тон
выше-ниже — иначе будем предсказывать непонятно что.»

So we ask four questions of the SAME space belief_core would use, with belief_core's own
metric (mean cos of phase difference — `_nearest`):

  1. SEPARATION  — same word (varied tempo/pitch/noise) vs different words.
  2. ORDER       — ANAGRAMS (кот/ток, нос/сон): identical phoneme SET, different order.
                   `CochlearPhaseAdapter.encode` averages the envelope over the WHOLE clip,
                   so it must be blind to order. If anagrams collapse, a whole-clip attractor
                   cannot be a word — it is a spectral timbre.
  3. TONE        — is similarity just «same pitch»? Correlate word-similarity against the
                   spectral-centroid distance; and check a word stays ITSELF when pitched
                   up/down (invariance) while different words at the SAME pitch stay apart.
  4. FRAMES      — does splitting the clip into k time-frames (fixed length k·21, which
                   belief_core CAN hold as one node) restore the order the average destroyed?

Verdict wanted: the representation (if any) on which a word-attractor is honest.
Run:  .venv/Scripts/python.exe -u scripts/cochlear_meaning_probe.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.phase_cochlear import CochlearPhaseAdapter  # noqa: E402
from core.phoneme_synthesizer import text_to_audio  # noqa: E402

SR = 22050          # the synthesizer's / cochlea's sample rate

RNG = np.random.default_rng(7)

# Anagram pairs share a phoneme SET but differ in ORDER — the sharpest test of whether a
# time-averaged spectrum can be a word. Minimal pairs differ by ONE phoneme — the finest
# distinction a word-attractor must keep.
WORDS = ["кот", "ток", "нос", "сон", "дом", "дым", "кит",
         "рука", "река", "мама", "папа", "привет", "пока"]
ANAGRAMS = [("кот", "ток"), ("нос", "сон")]
MINIMAL = [("дом", "дым"), ("кот", "кит"), ("рука", "река"), ("мама", "папа")]


def _resample(x: np.ndarray, factor: float) -> np.ndarray:
    """Tempo change — same voice, different speaking rate."""
    n = max(2, int(round(x.size * factor)))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x)


def _pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    """Pitch shift at (roughly) constant duration: resample, then restore length."""
    y = _resample(x, 2.0 ** (-semitones / 12.0))
    return np.interp(np.linspace(0, y.size - 1, x.size), np.arange(y.size), y)


def _variants(wav: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Different UTTERANCES of one word — what «the same word again» must survive."""
    out = [("clean", wav)]
    out.append(("slow", _resample(wav, 1.18)))
    out.append(("fast", _resample(wav, 0.85)))
    out.append(("high", _pitch_shift(wav, +3.0)))
    out.append(("low", _pitch_shift(wav, -3.0)))
    noisy = wav + RNG.normal(0, float(np.sqrt((wav ** 2).mean())) * 0.1, wav.size)
    out.append(("noisy", noisy))
    return out


def _centroid(wav: np.ndarray) -> float:
    """Spectral centroid (Hz) — the «how high does it sound» scalar. The tone axis."""
    spec = np.abs(np.fft.rfft(wav))
    freqs = np.fft.rfftfreq(wav.size, 1.0 / SR)
    tot = float(spec.sum())
    return float((spec * freqs).sum() / tot) if tot > 1e-9 else 0.0


def _whole(adapter: CochlearPhaseAdapter, wav: np.ndarray) -> np.ndarray:
    """What the substrate hears today: ONE phase vector for the whole clip."""
    return adapter.encode(wav)


def _framed(adapter: CochlearPhaseAdapter, wav: np.ndarray, k: int) -> np.ndarray:
    """k equal time-frames, each encoded like a clip → (k·21,) phases. Fixed length, so
    belief_core can hold it as ONE node — and the ORDER of the frames is preserved."""
    bounds = np.linspace(0, wav.size, k + 1, dtype=int)
    return np.concatenate([
        adapter.encode(wav[bounds[i]:bounds[i + 1]]) for i in range(k)
    ])


def _sim(a: np.ndarray, b: np.ndarray) -> float:
    """belief_core's OWN readout metric (`_nearest`): mean cos of the phase difference."""
    return float(np.cos(a - b).mean())


def _table(reps: dict, sigs: dict, labels: list[str]) -> None:
    print(f"{'representation':<16} {'within':>8} {'between':>8} {'gap':>7} "
          f"{'recog':>7} {'anagram':>8} {'minimal':>8}")
    print("-" * 66)
    for name in reps:
        within, between = [], []
        for i, j in itertools.combinations(range(len(labels)), 2):
            s = _sim(sigs[name][i], sigs[name][j])
            (within if labels[i] == labels[j] else between).append(s)
        # recognition: plant the CLEAN utterance of each word, classify every other variant
        proto = {w: sigs[name][labels.index(w)] for w in WORDS}   # index() → the clean one (first)
        hits = tot = 0
        for i, lab in enumerate(labels):
            if i == labels.index(lab):
                continue                       # skip the prototype itself
            best = max(WORDS, key=lambda w: _sim(sigs[name][i], proto[w]))
            hits += int(best == lab)
            tot += 1
        ana = np.mean([_sim(proto[a], proto[b]) for a, b in ANAGRAMS])
        mini = np.mean([_sim(proto[a], proto[b]) for a, b in MINIMAL])
        mu_w, mu_b = float(np.mean(within)), float(np.mean(between))
        print(f"{name:<16} {mu_w:>8.3f} {mu_b:>8.3f} {mu_w - mu_b:>7.3f} "
              f"{hits / max(1, tot):>7.1%} {ana:>8.3f} {mini:>8.3f}")


def main() -> None:
    print("=== Does the cochlear front carry MEANING, or only tone? ===\n")
    adapter = CochlearPhaseAdapter()
    print(f"cochlear channels: {adapter.n_channels}   metric: belief_core's mean-cos\n")

    labels: list[str] = []
    wavs: list[np.ndarray] = []
    for w in WORDS:                       # clean FIRST for every word → it is the prototype
        base = np.asarray(text_to_audio(w), dtype=float)
        for _vn, v in _variants(base):
            labels.append(w)
            wavs.append(v)
    # reorder so each word's clean variant is the first occurrence of that label
    print(f"{len(WORDS)} words × {len(_variants(wavs[0]))} utterances = {len(wavs)} clips "
          f"(tempo ±, pitch ±3 st, noise)\n")

    reps = {
        "whole (today)": lambda w: _whole(adapter, w),
        "framed k=3": lambda w: _framed(adapter, w, 3),
        "framed k=5": lambda w: _framed(adapter, w, 5),
        "framed k=7": lambda w: _framed(adapter, w, 7),
    }
    sigs = {name: [fn(w) for w in wavs] for name, fn in reps.items()}

    print("--- 1+2+4. separation / order / frames  (chance recog = 7.7%) ---")
    print("    within  = same word, other utterance  → want HIGH")
    print("    between = different words             → want LOW")
    print("    anagram = кот~ток, нос~сон            → want LOW (same phonemes, other ORDER)")
    print("    minimal = дом~дым, кот~кит …          → want LOW (one phoneme apart)\n")
    _table(reps, sigs, labels)

    # ---- 3. Is it just tone? --------------------------------------------------------
    print("\n--- 3. is similarity merely «same pitch»? ---")
    clean_idx = [labels.index(w) for w in WORDS]
    cents = np.array([_centroid(wavs[i]) for i in clean_idx])
    for name in reps:
        sims, dcent = [], []
        for a, b in itertools.combinations(range(len(WORDS)), 2):
            sims.append(_sim(sigs[name][clean_idx[a]], sigs[name][clean_idx[b]]))
            dcent.append(abs(cents[a] - cents[b]))
        r = float(np.corrcoef(sims, dcent)[0, 1])
        print(f"   {name:<16} corr(similarity, Δspectral-centroid) = {r:+.2f}"
              f"   {'← TONE explains it' if r < -0.6 else ''}")

    print("\n   pitch invariance — the SAME word pitched ±3 semitones vs a DIFFERENT word "
          "at the same pitch:")
    for name in reps:
        same_word_diff_pitch, diff_word_same_pitch = [], []
        for w in WORDS:
            i0 = labels.index(w)
            same_word_diff_pitch.append(_sim(sigs[name][i0], sigs[name][i0 + 3]))   # clean vs high
        for a, b in itertools.combinations(WORDS, 2):
            ia, ib = labels.index(a) + 3, labels.index(b) + 3                       # both «high»
            diff_word_same_pitch.append(_sim(sigs[name][ia], sigs[name][ib]))
        keeps = float(np.mean(same_word_diff_pitch))
        apart = float(np.mean(diff_word_same_pitch))
        verdict = "OK" if keeps > apart else "TONE WINS — pitch beats identity"
        print(f"   {name:<16} same-word/other-pitch {keeps:.3f}  vs  "
              f"other-word/same-pitch {apart:.3f}   → {verdict}")

    print("\n--- worst confusions (whole, prototypes) ---")
    proto = {w: sigs["whole (today)"][labels.index(w)] for w in WORDS}
    pairs = sorted(
        ((_sim(proto[a], proto[b]), a, b) for a, b in itertools.combinations(WORDS, 2)),
        reverse=True)[:6]
    for s, a, b in pairs:
        tag = " ← ANAGRAM" if (a, b) in ANAGRAMS or (b, a) in ANAGRAMS else ""
        print(f"   {a:>8} ~ {b:<8} {s:.3f}{tag}")


if __name__ == "__main__":
    main()
