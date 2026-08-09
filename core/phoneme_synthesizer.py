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
# Durations matched к Igor's recorded sample (compare_human_synth.py — synth
# was 0.6-0.85× human on stop-final words). Stressed vowels needed substantially
# more length; final stops needed longer closure + burst combination.
VOWEL_DUR = 0.13          # unstressed vowel base
STRESSED_BONUS = 0.070    # compromise — 0.09 made пат / multi-word phrases too long
CONS_DUR = 0.09
STOP_CLOSURE = 0.022      # closure noticeable but doesn't fatten short words
STOP_BURST = 0.050
STOP_RELEASE_TAIL = 0.035
TRAILING_SILENCE = 0.055
WORD_GAP = 0.090          # silence inserted between IPA words (espeak's space).
                          # Without it final stops of one word collide with the
                          # initial cons of the next — Igor heard a click
                          # between «привет» and «как».
CROSSFADE = 0.035         # raised-cosine fade between adjacent phonemes.
                          # 45 ms was tried and made short words feel rushed —
                          # too much of each phoneme dissolved into its
                          # neighbours. 35 ms keeps boundaries continuous
                          # without compressing perceived word length. The
                          # 40 %-cap in _crossfade_concat protects short chunks
                          # (Y-glide ~55 ms, stop burst ~45 ms) from being
                          # fully consumed by the fade.
F0_JITTER = 0.02          # ±2% breath-paced drift on F0

# Spoken-voice brightness for /api/voice/say (the OUT path only). bright>0 lifts
# F2/F3 so vowels are intelligible — front vowels (и/э/ы) otherwise lose their F2
# and collapse. Calibrated against Piper's per-vowel F2/F1 energy (2026-06-15);
# 1.2 chosen by ear (intelligible, no «писк»). The PERCEPTION path keeps the
# default bright=0 (canonical render, byte-identical — voice_prosody_probe guards it).
VOICE_BRIGHT = 1.2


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
    "s":  ("F", 4500, 5500, 6500, 0.0),   # lowered от 5/7/8 — real /s/ peaks
    "z":  ("F", 4000, 5000, 6000, 0.7),   # ~5 kHz, not 7; also survives lowpass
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
    # ── Coverage holes measured on real RU text (2026-06-10 intelligibility
    # pass): every symbol absent from this table rendered as 5 ms SILENCE —
    # holes in words. espeak-ru emits all of these:
    "ɕ":  ("F", 3000, 4200, 5200, 0.0),   # щ — palatal fricative, noise above ш
    "ʑ":  ("F", 2800, 4000, 5000, 0.7),   # зж/жж soft counterpart
    "ɵ":  ("V",  480, 1400, 2500, 0.8),   # reduced ё/о («жёлтый» → ʒˈɵɭtɨj)
    "ə":  ("V",  500, 1450, 2500, 0.7),   # schwa — reduced vowel safety
    "ɐ":  ("V",  650, 1300, 2500, 0.8),   # reduced а — safety
    "ɨ":  ("V",  320, 1650, 2700, 1.0),   # ы when espeak emits ɨ directly
    # EN phonemes — replies cite English terms (baddle, RAG, flow…); espeak
    # switches language and emits EN phonology. Coarse RU-adjacent stand-ins:
    # an approximated sound beats a silence hole mid-word.
    "ɹ":  ("N",  350, 1300, 2200, 0.9),   # EN r → trilled-r stand-in
    "ɔ":  ("V",  550,  900, 2600, 1.0),   # open o
    "ɒ":  ("V",  600,  950, 2600, 1.0),   # rounded a/o
    "ʊ":  ("V",  350,  800, 2600, 0.9),   # lax u
    "w":  ("N",  300,  700, 2300, 0.9),   # w-glide → u-coloured glide
    "θ":  ("F", 1800, 3200, 5000, 0.0),   # th → f-adjacent noise
    "ð":  ("F", 1600, 3000, 4800, 0.7),   # voiced th
    "ɣ":  ("F", 1400, 2400, 3800, 0.7),   # voiced velar fricative (г fricative)
    "ɜ":  ("V",  550, 1500, 2500, 0.9),   # EN mid central
    "æ":  ("V",  660, 1700, 2500, 1.0),   # EN ash
    "ŋ":  ("N",  280, 1100, 2200, 0.9),   # ng
}

# Punctuation → PAUSE seconds. Was: unknown symbol → 5 ms silence — sentences
# ran together (the largest measured intelligibility deficit for long replies:
# 9 of 13 unknown symbols on a real paragraph were , . ?). Durations are
# ordinary speech-pause scale; they stretch with the prosody `rate` like
# everything else.
PUNCT_PAUSE: dict[str, float] = {
    ".": 0.28, "!": 0.28, "?": 0.30, "…": 0.34,
    ",": 0.14, ";": 0.16, ":": 0.16, "—": 0.18, "–": 0.16,
}

# LOCUS = the formant target that vowel formants point TOWARD when adjacent
# к this consonant. Drives coarticulation: vowel's F1/F2/F3 start at the
# preceding consonant's locus, slide к the vowel's own target over the first
# ~25 % of duration, hold steady, then slide к the following consonant's
# locus in the last ~25 %. The signature of natural «smearing» — without it
# every phoneme has rigid formants and the ear hears boundaries.
#
# Loci by place of articulation (classical Russian phonetics + general F2
# locus literature): bilabial low F2, alveolar mid, velar high, palatal
# highest. F1 locus near 300 Hz (closure point); F3 around 2500 Hz unless
# the consonant clearly pulls it (palatal raises F3 too).
LOCUS: dict[str, tuple[float, float, float]] = {
    # Stops
    "p": (300, 800, 2500),  "b": (300, 800, 2500),    # bilabial
    "t": (300, 1800, 2700), "d": (300, 1800, 2700),   # alveolar
    "k": (300, 2000, 2500), "ɡ": (300, 2000, 2500),   # velar
    "g": (300, 2000, 2500),
    # Fricatives
    "f": (300,  900, 2500), "v": (300, 1000, 2500),
    "s": (300, 1900, 2800), "z": (300, 1900, 2800),
    "ʃ": (300, 2200, 2700), "ʒ": (300, 2200, 2700),
    "x": (300, 1500, 2500), "h": (300, 1500, 2500),
    # Nasals / liquids / glides
    "m": (300, 1000, 2200),
    "n": (300, 1800, 2400),
    "ɭ": (300, 1500, 2700), "l": (300, 1500, 2700),
    "r": (300, 1300, 2200),
    "j": (300, 2300, 3000),
    # Affricates
    "ts": (300, 2000, 2800),
    "tʃ": (300, 2300, 2700),
}

# Palatalization lifts the locus's F2 (and a little F3) — the same «soft»
# colour the Y-glide carries, but applied к the formant transition rather
# than as a separate insert.
def _locus_for(sym: str, palatalized: bool) -> tuple[float, float, float]:
    f1, f2, f3 = LOCUS.get(sym, (300.0, 1500.0, 2500.0))
    if palatalized:
        f2 = min(f2 * 1.30, 2400.0)
        f3 = min(f3 * 1.10, 3200.0)
    return f1, f2, f3


# Stress marker — sets a one-shot flag for the next vowel; skipped otherwise.
STRESS = "ˈ"
# Palatalization marker — raises F2 of the PRECEDING consonant (Russian
# softness: пять ≠ пат, день ≠ дан). Sub-IPA modifier, handled inline by
# ipa_to_audio rather than as a phoneme on its own.
PALATAL = "ʲ"
# Other markers we don't render — secondary stress, length, aspirate, quotes,
# brackets/guillemets (stray after the language-switch strip below).
SKIP = set("ˌːʰ\"'«»()[]")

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
    """Plain glottal harmonic series (no formant shaping) — used by fricatives /
    stops where the voicing tail rides on a wide noise band, не by formants.

    For vowels and nasals/liquids, use `_render_voiced_with_formants` instead —
    it builds source AND formant-resonance shaping in one pass so the
    harmonic structure is preserved (no AM sidebands).
    """
    t = np.arange(n) / SR
    drift = F0_JITTER * (
        np.sin(2 * np.pi * (4 + rng.rand() * 3) * t + rng.rand() * 6.28)
        + 0.5 * np.sin(2 * np.pi * (1 + rng.rand() * 2) * t + rng.rand() * 6.28)
    )
    f0_t = f0 * (1.0 + drift)
    phase = 2 * np.pi * np.cumsum(f0_t) / SR
    out = np.zeros(n)
    for k in range(1, 7):
        out += (1.0 / k) * np.sin(k * phase)
    shimmer = 1.0 + 0.03 * np.sin(2 * np.pi * (3 + rng.rand() * 2) * t)
    return (out / 3.0) * shimmer


def _render_voiced_with_formants(
    n: int, f0: float,
    formants_dynamic: list[np.ndarray],
    rng: np.random.RandomState,
    formant_bw: float = 150.0,
    n_harmonics: int = 30,
    bright: float = 0.0,
) -> np.ndarray:
    """Source-filter additive synthesis — clean formants, no AM splatter.

    Builds the glottal harmonic series (1..n_harmonics × F0) AND shapes each
    harmonic's amplitude by Gaussian proximity к each formant (exp(-Δ²/bw²)).
    Gaussian falls off much faster than Lorentzian (1/(1+Δ²/bw²)) — harmonics
    более чем 2 bw away from any formant get exp(-4)≈0.02 amplitude, so the
    spectrum actually GAPS between formants instead of carrying a broadband
    Lorentzian skirt. Match к human-speech formants which have sharp peaks
    + visible silence в the inter-formant valleys (see compare_human_synth.png).

    formants_dynamic: list of (n,)-shape arrays — F1(t), F2(t), F3(t). Time-
    varying so vowel formants can glide к neighbour-consonant loci.
    """
    t = np.arange(n) / SR
    drift = F0_JITTER * (
        np.sin(2 * np.pi * (4 + rng.rand() * 3) * t + rng.rand() * 6.28)
        + 0.5 * np.sin(2 * np.pi * (1 + rng.rand() * 2) * t + rng.rand() * 6.28)
    )
    f0_t = f0 * (1.0 + drift)
    phase_fund = 2 * np.pi * np.cumsum(f0_t) / SR
    # Per-formant weight — modest F2/F3 boost к remove F1 dominance («гулко»)
    # without making vowels too bright. Aggressive boost (0.8/1.4/1.2) pushed
    # «а»'s mid band к 0.37 vs human's 0.09 — too much (PERCEPTION path, bright=0).
    #
    # The SPOKEN voice (bright>0) lifts the upper formants: shallower spectral
    # tilt (1/k² → ~1/k, matching real lip-radiated speech) so F2 survives, with
    # F2 weight carrying the intelligibility (front vowels и/э/ы need a live F2).
    # F3 is lifted only GENTLY — an aggressive F3 boost made «и/э» squeal («писк»,
    # Igor) at high bright; F3 sits at ~2.6 kHz and over-driving it is thin/piercing.
    # bw narrows just slightly (too narrow = peaky/squeal). Measured against Piper's
    # per-vowel F2/F1 energy. bright=0 reproduces the canonical render exactly.
    tilt = 2.0 - 1.0 * float(bright)
    formant_weights = (1.0, 1.2 + 0.8 * float(bright), 1.1 + 0.30 * float(bright))
    bw_eff = formant_bw - 15.0 * float(bright)
    out = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        h_freq_t = f0_t * k                    # k-th harmonic instantaneous freq
        if h_freq_t.mean() > SR * 0.45:        # over Nyquist — skip
            break
        amp_t = np.zeros(n)
        for j, F_t in enumerate(formants_dynamic):
            w = formant_weights[j] if j < len(formant_weights) else 1.0
            amp_t += w * np.exp(-((h_freq_t - F_t) / bw_eff) ** 2)
        amp_t *= 1.0 / (k ** tilt)             # spectral tilt (1/k**tilt; bright→1/k)
        out += amp_t * np.sin(k * phase_fund)
    shimmer = 1.0 + 0.03 * np.sin(2 * np.pi * (3 + rng.rand() * 2) * t)
    out = out * shimmer
    # Peak cap — harmonic sum can still overshoot. Cap к 1.2 — matches the
    # softer 1/k² tilt's typical peak; vowels and stops thereby have
    # comparable raw peaks for the global normaliser.
    peak = float(np.max(np.abs(out))) + 1e-9
    if peak > 1.2:
        out = out * (1.2 / peak)
    return out


def _glide_trajectory(
    target: float, n: int, start: float | None, end: float | None,
    transition_frac: float = 0.25,
) -> np.ndarray:
    """Build a time-varying formant array: start → target (raised-cosine glide
    over ~transition_frac of duration) → steady → target → end (same on the
    out side). Either endpoint = None means «no neighbour» — that side stays
    at target (no transition). Drives vowel-side coarticulation: vowel
    formants point at the adjacent consonants' loci at the edges, holding
    steady in the middle."""
    arr = np.full(n, target, dtype=np.float64)
    t_in = int(n * transition_frac)
    t_out = int(n * transition_frac)
    if t_in > 1 and start is not None and abs(start - target) > 1e-6:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(t_in) / t_in)
        arr[:t_in] = start + (target - start) * ramp
    if t_out > 1 and end is not None and abs(end - target) > 1e-6:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(t_out) / t_out)
        arr[-t_out:] = target + (end - target) * ramp
    return arr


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
    prev_locus: tuple[float, float, float] | None = None,
    next_locus: tuple[float, float, float] | None = None,
    f0: float = F0_BASE,
    rate: float = 1.0,
    bright: float = 0.0,
) -> np.ndarray:
    """One IPA symbol → waveform. Unknown / skipped → tiny silence.

    `palatalized=True` (the symbol was followed by ʲ) raises F2 (and slightly
    F3) — the «soft» Russian consonant signature. Applied only к consonants.

    `prev_locus` / `next_locus` provide formant targets toward which vowel
    formants glide at the edges (coarticulation). Each is (F1, F2, F3) tuple
    from `_locus_for(neighbour_consonant)`, or None when there's no consonant
    on that side. Consonants ignore loci.

    `f0` / `rate` — prosody (substrate_voice_params): fundamental of the voiced
    source and tempo (durations ÷ rate). Defaults reproduce the historical
    voice exactly — the input path (PhoneticTextAdapter) stays canonical."""
    spec = FORMANTS.get(symbol)
    if spec is None:
        return np.zeros(int(0.005 * SR), dtype=np.float32)
    rate = max(0.5, float(rate))

    kind, F1, F2, F3, voicing = spec
    if palatalized and kind != "V":
        if kind == "S":
            F1 = F1 * PALATAL_F1_MULT  # stops use F1 for burst — must shift
        F2 = F2 * PALATAL_F2_MULT
        F3 = F3 * PALATAL_F3_MULT

    if kind == "V":
        dur = (VOWEL_DUR + (STRESSED_BONUS if stressed else 0.0)) / rate
        n = int(dur * SR)
        prev1, prev2, prev3 = prev_locus if prev_locus else (None, None, None)
        next1, next2, next3 = next_locus if next_locus else (None, None, None)
        f1_t = _glide_trajectory(F1, n, prev1, next1)
        f2_t = _glide_trajectory(F2, n, prev2, next2)
        f3_t = _glide_trajectory(F3, n, prev3, next3)
        # Source-filter additive (clean formants, no AM sidebands).
        wave = _render_voiced_with_formants(
            n, f0, [f1_t, f2_t, f3_t], rng, bright=bright,
        ) * voicing
        wave *= _envelope(n, 0.025, 0.035)

    elif kind == "N":
        n = int(VOWEL_DUR * 0.8 / rate * SR)
        # Nasals / liquids — same source-filter path as vowels (voiced + formant
        # resonance), но без coarticulation glides — formants static.
        f1_t = np.full(n, F1)
        f2_t = np.full(n, F2)
        f3_t = np.full(n, F3)
        wave = _render_voiced_with_formants(
            n, f0, [f1_t, f2_t, f3_t], rng, bright=bright,
        ) * voicing * 0.7
        wave *= _envelope(n, 0.020, 0.025)

    elif kind == "F":
        n = int(CONS_DUR / rate * SR)
        wave = _noise_band(n, (F1 + F2) * 0.4, (F2 + F3) * 0.6, rng) * 0.2
        if voicing > 0:
            wave += _voiced_source(n, f0, rng) * voicing * 0.25
        wave *= _envelope(n, 0.015, 0.020)
        peak = float(np.max(np.abs(wave))) + 1e-9
        if peak > 0.45:
            wave = wave * (0.45 / peak)
        # Per-chunk lowpass at 8 kHz — preserves /s/, /ʃ/ shipping (4-8 kHz)
        # while still killing near-Nyquist. The global lowpass downstream is
        # too aggressive for fricatives (compare3.py: /s/ band 5-8 kHz was
        # being CUT by the 4.5 kHz global filter, leaving silence).
        from scipy.signal import butter, filtfilt
        if len(wave) > 32:
            bf, af = butter(4, 8000.0 / (SR / 2.0), btype="low")
            wave = filtfilt(bf, af, wave.astype(np.float64)).astype(np.float32)

    elif kind == "S":
        c = int(STOP_CLOSURE / rate * SR)
        b = int(STOP_BURST / rate * SR)
        closure = np.zeros(c)
        burst = _noise_band(b, F1 * 0.5, F1 * 2.5, rng) * 0.3
        burst *= np.exp(-np.arange(b) / (b * 0.9))
        if voicing > 0:
            burst += _voiced_source(b, f0, rng) * voicing * 0.25
        burst *= _envelope(b, 0.008, STOP_RELEASE_TAIL)
        wave = np.concatenate([closure, burst])
        peak = float(np.max(np.abs(wave))) + 1e-9
        if peak > 0.6:
            wave = wave * (0.6 / peak)
        # Per-chunk anti-alias — burst noise can extend к 8 kHz для high-F1
        # stops. 6 kHz cutoff kills the near-Nyquist part causing sample-к-
        # sample clicks (compare3.py: «па та ка» step 0.4-0.6 mostly от bursts).
        from scipy.signal import butter, filtfilt
        if len(wave) > 32:
            bf, af = butter(4, 6000.0 / (SR / 2.0), btype="low")
            wave = filtfilt(bf, af, wave.astype(np.float64)).astype(np.float32)
    else:
        wave = np.zeros(int(0.005 * SR))

    return wave.astype(np.float32)


def _render_palatal_glide(
    rng: np.random.RandomState, f0: float = F0_BASE, rate: float = 1.0,
    bright: float = 0.0,
) -> np.ndarray:
    """Y-glide (~55 ms) — the «й» transition that gives Russian soft
    consonants their perceptual signature when followed by a vowel («пять»
    ≈ п-й-ать). The ear hears this glide more than the consonant's own
    formant shift.

    Uses the same source-filter additive path as vowels (clean formants,
    no AM splatter) — an earlier version ring-modulated the source through a
    legacy formant filter, which was contributing к the «цокания» Igor reported."""
    n = int(0.055 / max(0.5, float(rate)) * SR)
    # Palatal formants (high F2): F1=250 (close), F2=2300 (palatal), F3=3000
    formants = [np.full(n, 250.0), np.full(n, 2300.0), np.full(n, 3000.0)]
    wave = _render_voiced_with_formants(n, f0, formants, rng, bright=bright) * 0.9
    wave *= _envelope(n, 0.008, 0.018)
    return wave.astype(np.float32)


def engine_tone(speed_frac: float, dur: float = 0.25, seed: int = 7) -> np.ndarray:
    """The car's own engine note — a voiced buzz whose PITCH and TIMBRE rise with speed, so
    the substrate can HEAR how fast it is going (auditory proprioception). Same source-filter
    render as a vowel, but it is no phoneme — a steady growl, not an utterance.

    speed → BOTH the sub-octave fundamental (90→150 Hz — kept under an octave so a tone's 2·F0
    harmonics can't alias idle onto mid-speed) AND a sweeping body resonance (F1 350→1600 Hz).
    The moving formant is what makes speed an ORDERED direction in the cochlear bank: one
    spectral peak slides monotonically across the ERB channels (probe 2026-07-12: Spearman
    +0.98 speed↔cochlear-distance, vs +0.58 for a plain F0 sweep that octave-aliases). Load /
    throttle is DELIBERATELY not encoded here — it swamps the speed axis in the same 21 channels
    and the substrate already knows its own throttle from the motor slot; sound carries speed,
    effort binds across slots. Bright is a mild fixed engine colour, not a throttle read."""
    s = float(np.clip(speed_frac, 0.0, 1.0))
    f0 = 90.0 + 60.0 * s
    f1 = 350.0 + 1250.0 * s
    n = max(4, int(dur * SR))
    rng = np.random.RandomState(int(seed))
    formants = [np.full(n, f1), np.full(n, f1 * 1.8), np.full(n, 2400.0)]
    wave = _render_voiced_with_formants(n, f0, formants, rng, bright=0.3)
    wave *= _envelope(n, 0.03, 0.03)              # gentle attack/release — a sustained note, no click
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


def ipa_to_audio(
    ipa: str, seed: int = 7, f0: float = F0_BASE, rate: float = 1.0,
    bright: float = 0.0,
) -> np.ndarray:
    """IPA string → waveform (mono float32, sample rate SR).

    Honours ˈ stress (next vowel lengthened), ʲ palatalization of consonants
    (F2/F3 lifted), and crossfades phoneme boundaries. `seed` controls the
    breath-pace RNG (jitter on F0 / formants) — same seed + same text + same
    prosody → identical waveform, so downstream cochlear → phases is
    deterministic for tests / cache lookups.

    `f0` / `rate` — prosody from `substrate_voice_params` (the voice path);
    defaults are the historical flat voice — the PERCEPTION path stays
    canonical (text is heard neutrally; prosody belongs to the spoken OUT)."""
    rng = np.random.RandomState(int(seed))
    rate = max(0.5, float(rate))
    # Pass 1 — parse IPA into a list of phoneme tuples so we can look at
    # neighbours when rendering vowels (formant glides need both sides).
    # Word boundaries (whitespace in IPA) become a special "_WORD_GAP" marker so
    # pass 2 can insert silence between words — без этого final stop of one
    # word and initial cons of the next collide and the burst boundary clicks.
    WORD_GAP_MARK = "_WORD_GAP"
    PAUSE_MARK = "_PAUSE"
    parsed: list[tuple[str, bool, bool, str]] = []
    pause_durs: list[float] = []     # durations for PAUSE_MARK entries, in order
    next_stressed = False
    i = 0
    while i < len(ipa):
        ch = ipa[i]
        if ch == STRESS:
            next_stressed = True
            i += 1
            continue
        if ch == PALATAL:
            i += 1
            continue
        if ch in PUNCT_PAUSE:
            # Punctuation = a real speech pause (was: unknown → 5 ms silence,
            # sentences ran together). Swallows a preceding word gap — the
            # pause IS the gap.
            if parsed and parsed[-1][0] == WORD_GAP_MARK:
                parsed.pop()
            parsed.append((PAUSE_MARK, False, False, ""))
            pause_durs.append(PUNCT_PAUSE[ch])
            i += 1
            continue
        if ch.isspace():
            if parsed and parsed[-1][0] not in (WORD_GAP_MARK, PAUSE_MARK):
                parsed.append((WORD_GAP_MARK, False, False, ""))
            i += 1
            continue
        if ch in SKIP:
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
        palatalized = False
        if i < len(ipa) and ipa[i] == PALATAL:
            palatalized = True
            i += 1
        kind = FORMANTS.get(sym, ("",))[0]
        is_vowel = kind == "V"
        parsed.append((sym, palatalized, is_vowel and next_stressed, kind))
        if is_vowel:
            next_stressed = False

    # Pass 2 — render with neighbour-aware loci + Y-glide insertion.
    chunks: list[np.ndarray] = []
    last_was_vowel = False
    pause_i = 0
    for idx, (sym, palatalized, stressed, kind) in enumerate(parsed):
        if sym == WORD_GAP_MARK:
            chunks.append(np.zeros(int(WORD_GAP / rate * SR), dtype=np.float32))
            last_was_vowel = False
            continue
        if sym == PAUSE_MARK:
            dur = pause_durs[pause_i] if pause_i < len(pause_durs) else 0.2
            pause_i += 1
            chunks.append(np.zeros(int(dur / rate * SR), dtype=np.float32))
            last_was_vowel = False
            continue
        is_vowel = kind == "V"
        # Locate prev/next CONSONANT neighbour for vowel glides
        prev_locus = None
        next_locus = None
        if is_vowel:
            if idx > 0:
                p_sym, p_pal, _, p_kind = parsed[idx - 1]
                if p_kind != "V" and p_kind != "":
                    prev_locus = _locus_for(p_sym, p_pal)
            if idx < len(parsed) - 1:
                n_sym, n_pal, _, n_kind = parsed[idx + 1]
                if n_kind != "V" and n_kind != "":
                    next_locus = _locus_for(n_sym, n_pal)
        # Y-glide BEFORE palatalized consonant if preceded by a vowel («мать»)
        if palatalized and not is_vowel and last_was_vowel:
            chunks.append(_render_palatal_glide(rng, f0=f0, rate=rate, bright=bright))
        chunks.append(
            _render_phoneme(sym, stressed, rng, palatalized, prev_locus,
                            next_locus, f0=f0, rate=rate, bright=bright)
        )
        # Y-glide AFTER palatalized consonant if followed by a vowel («пять»)
        if palatalized and not is_vowel:
            if idx < len(parsed) - 1 and parsed[idx + 1][3] == "V":
                chunks.append(_render_palatal_glide(rng, f0=f0, rate=rate, bright=bright))
        last_was_vowel = is_vowel
    if not chunks:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    out = _crossfade_concat(chunks)
    # Final anti-alias 5.5 kHz lowpass + per-chunk filters в the fricative
    # / stop branches together. /s/ band was moved lower (4-7 kHz) so it
    # survives the 5.5 kHz cutoff while still sitting above /ʃ/.
    from scipy.signal import butter, filtfilt
    b, a = butter(6, 5500.0 / (SR / 2.0), btype="low")
    out = filtfilt(b, a, out.astype(np.float64)).astype(np.float32)
    # Soft-clip к catch crossfade overshoots без sharp transitions.
    cap = 1.2
    out = np.tanh(out / cap) * cap
    # Trailing silence — natural «end of utterance» cue.
    tail = np.zeros(int(TRAILING_SILENCE * SR), dtype=np.float32)
    return np.concatenate([out, tail])


# ── G2P entry point ─────────────────────────────────────────────────────────

# Lazy globals — phonemizer can be slow to import + espeak-ng init isn't free.
# ⊙ The BACKEND is what's kept, not just the module. `phonemizer.phonemize()` builds a fresh
# EspeakBackend on EVERY call — each one dlopen'ing libespeak-ng and enumerating its voice table.
# A profile of a talking substrate caught it: 40 × LoadLibrary and 10 × list_voices across 30 ticks,
# ~20 ms/tick of pure setup for a voice that never changes. espeak-ng init isn't free, said the
# comment above — and we were paying it per word.
_BACKENDS: dict = {}


def _phonemize_one(text: str, language: str = "ru") -> str:
    """Cyrillic → IPA. Lazy-imports phonemizer; raises RuntimeError if
    espeak-ng isn't reachable on this machine."""
    backend = _BACKENDS.get(language)
    if backend is None:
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
            from phonemizer.backend import EspeakBackend  # type: ignore
        except ImportError as exc:  # pragma: no cover — bootstrap-time check
            raise RuntimeError(
                "phonemizer not installed (pip install phonemizer + system espeak-ng)"
            ) from exc
        # same settings the top-level phonemize() was passing through, held per language
        backend = EspeakBackend(language, with_stress=True, preserve_punctuation=True)
        _BACKENDS[language] = backend
    out = backend.phonemize([text], strip=False)
    return out[0].strip()


def text_to_audio(
    text: str, language: str = "ru", seed: int = 7,
    f0: float = F0_BASE, rate: float = 1.0,
    bright: float = 0.0,
) -> np.ndarray:
    """text → IPA → pseudo-audio waveform. Empty text → zeros (50 ms).

    Repeated identical letters (e.g. «шшшш», «оооо») are collapsed before
    phonemize: espeak transcribes «шшшш» as ʃˌɑʃˌɑʃˌɑʃˈɑ — inserting a
    phantom vowel /ɑ/ between every duplicate consonant, which the ear
    hears as «ш-а-ш-а-ш-а» (Igor's «разрывно 3 раза»). Collapsing к a
    single «ш» renders one clean fricative.

    `f0` / `rate` — prosody (см. ipa_to_audio): the SPOKEN voice passes the
    substrate's state here (/api/voice/say ← substrate_voice_params); the
    PERCEPTION path (PhoneticTextAdapter) keeps the canonical defaults.
    """
    import re
    text = (text or "").strip()
    if not text:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    text = re.sub(r"(\w)\1{2,}", r"\1", text, flags=re.IGNORECASE | re.UNICODE)
    ipa = _phonemize_one(text, language=language)
    # espeak wraps foreign words in language-switch markers — «(en)flow(ru)» —
    # which are meta, not phonemes; unrendered they became silence holes
    # (measured ×237 paired on a real doc with English terms).
    ipa = re.sub(r"\([a-z-]{2,10}\)", " ", ipa)
    return ipa_to_audio(ipa, seed=seed, f0=f0, rate=rate, bright=bright)
