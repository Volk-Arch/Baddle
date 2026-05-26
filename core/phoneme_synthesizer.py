"""IPA → pseudo-audio waveform synthesis (formant-based).

A lightweight formant synthesizer used to render text-as-audio so it can flow
through the SAME cochlear path the microphone uses (adapters/phase_cochlear).
Каждая IPA-буква = (kind, F1, F2, F3, voicing) — sum of formant sines on a
voiced glottal source for vowels/nasals/liquids, band-limited noise for
fricatives, closure+burst for stops. Stress-aware (ˈ lengthens the next vowel)
and crossfaded between phonemes to avoid clicks.

NOT a TTS — it's a perceptual stand-in. Goal: text gets a cochlear pattern
that carries phonetic structure (HOMOPHONE collapse, PHONETIC pairs close,
SEMANTIC far). Measured on probe set: phases through CochlearPhaseAdapter
correlate +0.68 with IPA-edit distance, orthogonal to embedder cosine
(corr ≈ 0). See docs/encoders-pipeline.md once written up.

phonemizer + espeak-ng are imported lazily so unit tests без них still load
the rest of the package. If espeak-ng isn't on PATH, `text_to_audio` raises;
callers (PhoneticTextAdapter) can decide what to do.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np


# ── Synthesis parameters ────────────────────────────────────────────────────
SR = 22050
F0_BASE = 120.0           # voiced source fundamental (Hz)
VOWEL_DUR = 0.13          # base vowel length — was 0.16, made «суп» u sound bloated
STRESSED_BONUS = 0.045    # was 0.06 — same compactness reason
CONS_DUR = 0.09
STOP_CLOSURE = 0.015      # was 0.04 — final stops were lost behind it
STOP_BURST = 0.045        # was 0.022 — burst is the perceptual signal, give it room
STOP_RELEASE_TAIL = 0.030 # raised-cosine fade-out on the burst — was 0.018, abrupt
TRAILING_SILENCE = 0.050  # appended to every utterance so the «cutoff» registers
                          # as natural end, not the digital snap Igor heard
CROSSFADE = 0.035         # raised-cosine fade between adjacent phonemes.
                          # 45 ms was tried and made short words feel rushed —
                          # too much of each phoneme dissolved into its
                          # neighbours. 35 ms keeps boundaries continuous
                          # without compressing perceived word length. The
                          # 40 %-cap in _crossfade_concat protects short chunks
                          # (Y-glide ~55 ms, stop burst ~45 ms) from being
                          # fully consumed by the fade.
F0_JITTER = 0.02          # ±2% breath-paced drift on F0
FORMANT_JITTER = 0.02     # ±2% breath-paced drift on each formant


# IPA char → (kind, F1, F2, F3, voicing). Kind:
#   V = vowel (voiced source × formants)
#   N = nasal / liquid / glide (voiced, formant-shaped, slightly lower amp)
#   F = fricative (band-limited noise centred between F1 and F2)
#   S = stop (closure + burst centred at F1)
# Voicing ∈ [0, 1] modulates the harmonic-source amplitude. Formant values
# in Hz are the conventional Russian-phonetics targets — coarse but enough
# for the cochlear bank to differentiate phonemes downstream.
FORMANTS: dict[str, tuple[str, float, float, float, float]] = {
    # Vowels (espeak emits both stressed and reduced variants)
    "a":  ("V",  700, 1200, 2600, 1.0),
    "ɑ":  ("V",  700, 1100, 2600, 1.0),
    "o":  ("V",  500,  800, 2600, 1.0),
    "u":  ("V",  300,  700, 2600, 1.0),
    "e":  ("V",  500, 1700, 2600, 1.0),
    "ɛ":  ("V",  600, 1700, 2500, 1.0),
    "i":  ("V",  280, 2300, 3000, 1.0),
    "y":  ("V",  300, 1500, 2400, 1.0),
    "ɪ":  ("V",  400, 1900, 2600, 0.7),
    "ʌ":  ("V",  600, 1300, 2400, 0.7),
    # Nasals / liquids / glides
    "m":  ("N",  250, 1000, 2200, 0.9),
    "n":  ("N",  250, 1700, 2400, 0.9),
    "ɭ":  ("N",  300, 1500, 2700, 0.9),
    "l":  ("N",  300, 1500, 2700, 0.9),
    "r":  ("N",  350, 1300, 2200, 0.9),
    "j":  ("N",  250, 2300, 3000, 0.9),
    # Fricatives
    "f":  ("F", 2000, 3500, 5500, 0.0),
    "v":  ("F", 1500, 3000, 5000, 0.7),
    "s":  ("F", 5000, 7000, 8000, 0.0),
    "z":  ("F", 4500, 6500, 7500, 0.7),
    "ʃ":  ("F", 2500, 3500, 4500, 0.0),
    "ʒ":  ("F", 2500, 3500, 4500, 0.7),
    "x":  ("F", 1500, 2500, 4000, 0.0),
    "h":  ("F", 1500, 2500, 4000, 0.0),
    # Stops
    "p":  ("S",  800, 1500, 2500, 0.0),
    "b":  ("S",  800, 1500, 2500, 0.7),
    "t":  ("S", 3500, 4000, 5000, 0.0),
    "d":  ("S", 3500, 4000, 5000, 0.7),
    "k":  ("S", 1800, 2500, 3000, 0.0),
    "ɡ":  ("S", 1800, 2500, 3000, 0.7),
    "g":  ("S", 1800, 2500, 3000, 0.7),
    # Affricates — single-frame stop burst (simplified)
    "ts": ("S", 4000, 5000, 6000, 0.0),
    "tʃ": ("S", 2500, 3500, 4500, 0.0),
}

# Stress marker — sets a one-shot flag for the next vowel; skipped otherwise.
STRESS = "ˈ"
# Palatalization marker — raises F2 of the PRECEDING consonant (Russian
# softness: пять ≠ пат, день ≠ дан). Sub-IPA modifier, handled inline by
# ipa_to_audio rather than as a phoneme on its own.
PALATAL = "ʲ"
# Other markers we don't render — secondary stress, length, aspirate, quotes.
SKIP = set("ˌːʰ\"'")

# Palatalization formant shifts. For non-stops (nasals/liquids/fricatives) the
# F2 rise is the perceptual signature of «soft» — ~+25% takes an alveolar F2
# (~1700 Hz) toward palatal F2 (~2200 Hz). For STOPS we also raise F1 — that's
# what controls burst centre frequency in the synth (palatal stops have a
# higher-pitched burst, ~3500 → ~4000+ Hz for a soft т).
PALATAL_F1_MULT = 1.15  # applied to stops; mild on others
PALATAL_F2_MULT = 1.25
PALATAL_F3_MULT = 1.10


# ── Building blocks ─────────────────────────────────────────────────────────

def _voiced_source(n: int, f0: float, rng: np.random.RandomState) -> np.ndarray:
    """Glottal-ish source: 6 harmonics, 1/k roll-off, slow drift in F0 +
    a tiny shimmer on amplitude. Breath-paced (≈4-7 Hz) — not buzzy."""
    t = np.arange(n) / SR
    drift = F0_JITTER * (
        np.sin(2 * np.pi * (4 + rng.rand() * 3) * t + rng.rand() * 6.28)
        + 0.5 * np.sin(2 * np.pi * (1 + rng.rand() * 2) * t + rng.rand() * 6.28)
    )
    f0_t = f0 * (1.0 + drift)
    phase = 2 * np.pi * np.cumsum(f0_t) / SR  # integrate frequency → phase
    out = np.zeros(n)
    for k in range(1, 7):
        out += (1.0 / k) * np.sin(k * phase)
    shimmer = 1.0 + 0.03 * np.sin(2 * np.pi * (3 + rng.rand() * 2) * t)
    return (out / 3.0) * shimmer


def _formant_filter(
    source: np.ndarray,
    formants: tuple[float, float, float],
    rng: np.random.RandomState,
) -> np.ndarray:
    """Amplitude-shape the source by 3 formant resonances. Each formant
    breathes (slow jitter) so the spectrum doesn't sound like a pure-sine chime."""
    n = len(source)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for j, F in enumerate(formants):
        amp = 1.0 / (j + 1)
        wobble = FORMANT_JITTER * np.sin(
            2 * np.pi * (3 + rng.rand() * 4) * t + rng.rand() * 6.28
        )
        F_t = F * (1.0 + wobble)
        phase = 2 * np.pi * np.cumsum(F_t) / SR
        out += amp * source * np.sin(phase)
    return out


def _noise_band(n: int, low: float, high: float, rng: np.random.RandomState) -> np.ndarray:
    """White noise band-limited to [low, high] Hz via real-FFT mask."""
    x = rng.randn(n)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    mask = (freqs >= low) & (freqs <= high)
    spec *= mask
    return np.fft.irfft(spec, n) * 4.0


def _envelope(n: int, attack: float = 0.02, release: float = 0.025) -> np.ndarray:
    """Raised-cosine attack/release. Smooth → no clicks at boundaries."""
    env = np.ones(n)
    a = min(int(attack * SR), n // 2)
    r = min(int(release * SR), n // 2)
    if a > 1:
        env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if r > 1:
        env[-r:] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r)[::-1] / r)
    return env


def _render_phoneme(
    symbol: str,
    stressed: bool,
    rng: np.random.RandomState,
    palatalized: bool = False,
) -> np.ndarray:
    """One IPA symbol → waveform. Unknown / skipped → tiny silence.

    `palatalized=True` (the symbol was followed by ʲ) raises F2 (and slightly
    F3) — the «soft» Russian consonant signature. Applied only to consonants;
    vowels ignore it (palatalization on a vowel in espeak's RU output is
    usually carried by the preceding consonant)."""
    spec = FORMANTS.get(symbol)
    if spec is None:
        return np.zeros(int(0.005 * SR), dtype=np.float32)

    kind, F1, F2, F3, voicing = spec
    if palatalized and kind != "V":
        if kind == "S":
            F1 = F1 * PALATAL_F1_MULT  # stops use F1 for burst — must shift
        F2 = F2 * PALATAL_F2_MULT
        F3 = F3 * PALATAL_F3_MULT

    if kind == "V":
        dur = VOWEL_DUR + (STRESSED_BONUS if stressed else 0.0)
        n = int(dur * SR)
        src = _voiced_source(n, F0_BASE, rng)
        wave = _formant_filter(src, (F1, F2, F3), rng) * voicing
        wave *= _envelope(n, 0.025, 0.035)

    elif kind == "N":
        n = int(VOWEL_DUR * 0.8 * SR)
        src = _voiced_source(n, F0_BASE, rng) * 0.6
        wave = _formant_filter(src, (F1, F2, F3), rng) * voicing
        wave *= _envelope(n, 0.020, 0.025)

    elif kind == "F":
        n = int(CONS_DUR * SR)
        wave = _noise_band(n, (F1 + F2) * 0.4, (F2 + F3) * 0.6, rng) * 0.4
        if voicing > 0:
            wave += _voiced_source(n, F0_BASE, rng) * voicing * 0.3
        wave *= _envelope(n, 0.015, 0.020)

    elif kind == "S":
        c = int(STOP_CLOSURE * SR)
        b = int(STOP_BURST * SR)
        closure = np.zeros(c)
        burst = _noise_band(b, F1 * 0.5, F1 * 2.5, rng) * 1.0
        # Slower decay (b * 0.9 vs old 0.5) — burst doesn't snap к zero,
        # carries the place-of-articulation cue for longer; voiced stops also
        # get a longer voicing tail.
        burst *= np.exp(-np.arange(b) / (b * 0.9))
        if voicing > 0:
            burst += _voiced_source(b, F0_BASE, rng) * voicing * 0.5
        burst *= _envelope(b, 0.001, STOP_RELEASE_TAIL)
        wave = np.concatenate([closure, burst])
    else:
        wave = np.zeros(int(0.005 * SR))

    return wave.astype(np.float32)


def _render_palatal_glide(rng: np.random.RandomState) -> np.ndarray:
    """Y-glide (~55 ms) — the «й» transition that gives Russian soft
    consonants their perceptual signature when followed by a vowel («пять»
    ≈ п-й-ать). The ear hears this glide more than the consonant's own
    formant shift.

    Length is generous on purpose: two 15 ms crossfades (with the preceding
    consonant + the following vowel) eat 30 ms; the audible glide is what
    remains. At 55 ms ≈ 25 ms of clean palatal colour survives, which is
    enough for Russian ears to register «soft»."""
    n = int(0.055 * SR)
    src = _voiced_source(n, F0_BASE, rng) * 0.9
    # Palatal formants (high F2): F1=250 (close), F2=2300 (palatal), F3=3000
    wave = _formant_filter(src, (250.0, 2300.0, 3000.0), rng) * 1.05
    wave *= _envelope(n, 0.008, 0.018)
    return wave.astype(np.float32)


def _crossfade_concat(chunks: list[np.ndarray]) -> np.ndarray:
    """Concatenate with raised-cosine crossfade.

    Crossfade length adapts: capped at CROSSFADE, then к 40 % of whichever
    neighbour is shorter. With CROSSFADE 45 ms and a 55 ms Y-glide the cap
    is 22 ms — фаза fades 22 ms on each side, ~11 ms of clean colour
    survives. A stop burst (45 ms) gets 18 ms on each side, ~9 ms audible
    centre. Pure half-cap would have consumed the entire short chunk.
    """
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = chunks[0].astype(np.float32)
    fade_n = int(CROSSFADE * SR)
    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        n = min(fade_n, int(len(out) * 0.4), int(len(nxt) * 0.4))
        if n < 2:
            out = np.concatenate([out, nxt])
            continue
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        tail = out[-n:] * (1.0 - ramp) + nxt[:n] * ramp
        out = np.concatenate([out[:-n], tail, nxt[n:]])
    return out


def ipa_to_audio(ipa: str, seed: int = 7) -> np.ndarray:
    """IPA string → waveform (mono float32, sample rate SR).

    Honours ˈ stress (next vowel lengthened), ʲ palatalization of consonants
    (F2/F3 lifted), and crossfades phoneme boundaries. `seed` controls the
    breath-pace RNG (jitter on F0 / formants) — same seed + same text →
    identical waveform, so downstream cochlear → phases is deterministic for
    tests / cache lookups."""
    rng = np.random.RandomState(int(seed))
    chunks: list[np.ndarray] = []
    next_stressed = False
    last_was_vowel = False
    i = 0
    while i < len(ipa):
        ch = ipa[i]
        if ch == STRESS:
            next_stressed = True
            i += 1
            continue
        if ch == PALATAL:
            # Lone ʲ (no consonant in front) — skip; palatalization is consumed
            # one char back in the consonant branch below.
            i += 1
            continue
        if ch in SKIP or ch.isspace():
            i += 1
            continue
        sym: Optional[str] = None
        if i + 1 < len(ipa):
            two = ipa[i:i + 2]
            if two in FORMANTS:
                sym = two
                i += 2
        if sym is None:
            sym = ch
            i += 1
        # Peek for ʲ — palatalize this consonant if so (and consume the ʲ).
        palatalized = False
        if i < len(ipa) and ipa[i] == PALATAL:
            palatalized = True
            i += 1
        is_vowel = FORMANTS.get(sym, ("",))[0] == "V"
        # Y-glide is the perceptual carrier of «softness». Insert it BEFORE
        # the palatalized consonant if the preceding sound was a vowel
        # («мать» = м-а-й-тʲ — final stop coloured by the dying vowel)
        # AND AFTER if a vowel follows («пять» = п-й-а-тʲ — onset coloured).
        if palatalized and not is_vowel and last_was_vowel:
            chunks.append(_render_palatal_glide(rng))
        chunks.append(
            _render_phoneme(sym, is_vowel and next_stressed, rng, palatalized)
        )
        if palatalized and not is_vowel:
            j = i
            while j < len(ipa) and ipa[j] in SKIP | {PALATAL, STRESS}:
                j += 1
            if j < len(ipa):
                next_sym = ipa[j:j + 2] if ipa[j:j + 2] in FORMANTS else ipa[j]
                if FORMANTS.get(next_sym, ("",))[0] == "V":
                    chunks.append(_render_palatal_glide(rng))
        if is_vowel:
            next_stressed = False
        last_was_vowel = is_vowel
    if not chunks:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    out = _crossfade_concat(chunks)
    # Trailing silence — without this, even a smoothly enveloped final stop
    # ends in <3 ms of audible signal followed by zero, which the ear hears
    # as a digital cutoff. ~50 ms of silence lets the brain register the
    # end naturally (Igor's «цифровой обрыв»).
    tail = np.zeros(int(TRAILING_SILENCE * SR), dtype=np.float32)
    return np.concatenate([out, tail])


# ── G2P entry point ─────────────────────────────────────────────────────────

# Lazy globals — phonemizer can be slow to import + espeak-ng init isn't free.
_PHONEMIZE = None


def _phonemize_one(text: str, language: str = "ru") -> str:
    """Cyrillic → IPA. Lazy-imports phonemizer; raises RuntimeError if
    espeak-ng isn't reachable on this machine."""
    global _PHONEMIZE
    if _PHONEMIZE is None:
        # On Windows espeak-ng installs under "Program Files" — the phonemizer
        # backend won't find libespeak-ng.dll without explicit env vars.
        if os.name == "nt":
            os.environ.setdefault(
                "PHONEMIZER_ESPEAK_LIBRARY",
                r"C:\Program Files\eSpeak NG\libespeak-ng.dll",
            )
            os.environ.setdefault(
                "PHONEMIZER_ESPEAK_PATH",
                r"C:\Program Files\eSpeak NG\espeak-ng.exe",
            )
        try:
            from phonemizer import phonemize as _ph  # type: ignore
        except ImportError as exc:  # pragma: no cover — bootstrap-time check
            raise RuntimeError(
                "phonemizer not installed (pip install phonemizer + system espeak-ng)"
            ) from exc
        _PHONEMIZE = _ph
    out = _PHONEMIZE(
        [text], language=language, backend="espeak",
        with_stress=True, preserve_punctuation=True,
    )
    return out[0].strip()


def text_to_audio(text: str, language: str = "ru", seed: int = 7) -> np.ndarray:
    """text → IPA → pseudo-audio waveform. Empty text → zeros (50 ms)."""
    text = (text or "").strip()
    if not text:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    ipa = _phonemize_one(text, language=language)
    return ipa_to_audio(ipa, seed=seed)
