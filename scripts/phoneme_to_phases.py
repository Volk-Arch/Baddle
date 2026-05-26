"""Phoneme → pseudo-audio → AudioPhaseAdapter phases.

The third measurement (after embedder cosine + IPA edit). Tests whether the SAME
function that encodes microphone audio (adapters.phase_audio.AudioPhaseAdapter)
can ALSO encode text, by rendering each IPA transcription as a tiny formant
synthesizer waveform and feeding that through the unmodified audio adapter.

Per probe pair we get a third number — `phase_d` = circular distance between
the two 8-channel phase vectors, normalised to [0,1] (1 = antiphase on every
channel). Side-by-side with ipa_edit and 1−cos(embed):
  HOMOPHONE   should collapse on phase_d AND on ipa_edit
  PHONETIC    should be low on phase_d, mid on the others
  SEMANTIC    should be high on phase_d, low on 1−cos
  UNRELATED   high everywhere

If phase_d tracks ipa_edit, we've shown text can ride the audio channel —
microphone and text become one stream into the substrate. If it doesn't, the
8-channel summary is too coarse for phonemes and we need a wider bank (24 ERB).

Saves a WAV per unique probe word under scripts/g2p_wavs/ for an ear sanity-check.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

os.environ.setdefault(
    "PHONEMIZER_ESPEAK_LIBRARY", r"C:\Program Files\eSpeak NG\libespeak-ng.dll"
)
os.environ.setdefault(
    "PHONEMIZER_ESPEAK_PATH", r"C:\Program Files\eSpeak NG\espeak-ng.exe"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from phonemizer import phonemize
from scipy.io import wavfile

from adapters.phase_audio import AudioPhaseAdapter
from adapters.phase_cochlear import CochlearPhaseAdapter
from adapters.text import APIEmbedder
from core.phoneme_ensemble import PhonemeEnsemble


SR = 22050
F0_BASE = 120.0  # voiced fundamental (Hz)
VOWEL_DUR = 0.16        # was 0.10 — Igor's ear: it sounded like x5 speed
STRESSED_BONUS = 0.06   # +60ms on the vowel that follows ˈ
CONS_DUR = 0.09
STOP_CLOSURE = 0.04
STOP_BURST = 0.022
CROSSFADE = 0.015       # raised-cosine fade between adjacent phonemes (kills clicks)
F0_JITTER = 0.02        # ±2% on the source fundamental (kills "digital purity")
FORMANT_JITTER = 0.02   # ±2% on each formant
# One RandomState per render call — same input, same wobble (deterministic for tests).
_RNG = np.random.RandomState(7)


# IPA char → (kind, F1, F2, F3, voicing).
# kind: V=vowel, N=nasal/liquid/glide (voiced consonants with formants),
#       F=fricative (noise band centred between F1 and F2), S=stop (closure+burst at F1).
# Voicing ∈ [0,1] modulates the F0-harmonic source amplitude.
FORMANTS: dict[str, tuple[str, float, float, float, float]] = {
    # Vowels (stressed and unstressed Russian inventory espeak emits)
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
    # Nasals / liquids / glides (voiced, formant-shaped)
    "m":  ("N",  250, 1000, 2200, 0.9),
    "n":  ("N",  250, 1700, 2400, 0.9),
    "ɭ":  ("N",  300, 1500, 2700, 0.9),
    "l":  ("N",  300, 1500, 2700, 0.9),
    "r":  ("N",  350, 1300, 2200, 0.9),
    "j":  ("N",  250, 2300, 3000, 0.9),
    # Fricatives (noise centred between F1 and F2)
    "f":  ("F", 2000, 3500, 5500, 0.0),
    "v":  ("F", 1500, 3000, 5000, 0.7),
    "s":  ("F", 5000, 7000, 8000, 0.0),
    "z":  ("F", 4500, 6500, 7500, 0.7),
    "ʃ":  ("F", 2500, 3500, 4500, 0.0),
    "ʒ":  ("F", 2500, 3500, 4500, 0.7),
    "x":  ("F", 1500, 2500, 4000, 0.0),
    "h":  ("F", 1500, 2500, 4000, 0.0),
    # Stops (closure + burst at F1)
    "p":  ("S",  800, 1500, 2500, 0.0),
    "b":  ("S",  800, 1500, 2500, 0.7),
    "t":  ("S", 3500, 4000, 5000, 0.0),
    "d":  ("S", 3500, 4000, 5000, 0.7),
    "k":  ("S", 1800, 2500, 3000, 0.0),
    "ɡ":  ("S", 1800, 2500, 3000, 0.7),
    "g":  ("S", 1800, 2500, 3000, 0.7),
    # Affricates — render as stop-burst (simplified, one frame)
    "ts": ("S", 4000, 5000, 6000, 0.0),
    "tʃ": ("S", 2500, 3500, 4500, 0.0),
}


def _voiced_source(n: int, f0: float) -> np.ndarray:
    """Glottal-ish source: 6 harmonics, 1/k roll-off, slow jitter on F0 + a tiny
    shimmer on amplitude. Drift makes the wobble feel breath-paced, not buzzy.
    """
    t = np.arange(n) / SR
    # Slow F0 drift: ±F0_JITTER, two random sinusoids @ 4-7 Hz.
    drift = F0_JITTER * (
        np.sin(2 * np.pi * (4 + _RNG.rand() * 3) * t + _RNG.rand() * 6.28)
        + 0.5 * np.sin(2 * np.pi * (1 + _RNG.rand() * 2) * t + _RNG.rand() * 6.28)
    )
    f0_t = f0 * (1.0 + drift)
    # Integrate frequency → phase
    phase = 2 * np.pi * np.cumsum(f0_t) / SR
    out = np.zeros(n)
    for k in range(1, 7):
        out += (1.0 / k) * np.sin(k * phase)
    # Amplitude shimmer ±3%
    shimmer = 1.0 + 0.03 * np.sin(2 * np.pi * (3 + _RNG.rand() * 2) * t)
    return (out / 3.0) * shimmer


def _formant_filter(source: np.ndarray, formants: tuple[float, float, float]) -> np.ndarray:
    """Amplitude-shape by 3 formant resonances; each formant has its own slow
    jitter so the spectrum breathes (otherwise it's a pure-sine chime)."""
    n = len(source)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for j, F in enumerate(formants):
        amp = 1.0 / (j + 1)
        wobble = FORMANT_JITTER * np.sin(
            2 * np.pi * (3 + _RNG.rand() * 4) * t + _RNG.rand() * 6.28
        )
        F_t = F * (1.0 + wobble)
        phase = 2 * np.pi * np.cumsum(F_t) / SR
        out += amp * source * np.sin(phase)
    return out


def _noise_band(n: int, low: float, high: float) -> np.ndarray:
    """White noise band-limited to [low, high] Hz via real-FFT mask."""
    x = _RNG.randn(n)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    mask = (freqs >= low) & (freqs <= high)
    spec *= mask
    return np.fft.irfft(spec, n) * 4.0


def _envelope(n: int, attack: float = 0.02, release: float = 0.025) -> np.ndarray:
    """Raised-cosine (Hanning-half) attack & release. Smooth = no clicks."""
    env = np.ones(n)
    a = min(int(attack * SR), n // 2)
    r = min(int(release * SR), n // 2)
    if a > 1:
        env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if r > 1:
        env[-r:] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r)[::-1] / r)
    return env


def render_phoneme(symbol: str, stressed: bool = False) -> np.ndarray:
    """One IPA symbol → waveform. `stressed` lengthens vowels (after a ˈ marker)."""
    spec = FORMANTS.get(symbol)
    if spec is None:
        return np.zeros(int(0.005 * SR), dtype=np.float32)

    kind, F1, F2, F3, voicing = spec

    if kind == "V":
        dur = VOWEL_DUR + (STRESSED_BONUS if stressed else 0.0)
        n = int(dur * SR)
        src = _voiced_source(n, F0_BASE)
        wave = _formant_filter(src, (F1, F2, F3)) * voicing
        wave *= _envelope(n, 0.025, 0.035)

    elif kind == "N":
        n = int(VOWEL_DUR * 0.8 * SR)
        src = _voiced_source(n, F0_BASE) * 0.6
        wave = _formant_filter(src, (F1, F2, F3)) * voicing
        wave *= _envelope(n, 0.020, 0.025)

    elif kind == "F":
        n = int(CONS_DUR * SR)
        wave = _noise_band(n, (F1 + F2) * 0.4, (F2 + F3) * 0.6) * 0.4
        if voicing > 0:
            wave += _voiced_source(n, F0_BASE) * voicing * 0.3
        wave *= _envelope(n, 0.015, 0.020)

    elif kind == "S":
        c = int(STOP_CLOSURE * SR)
        b = int(STOP_BURST * SR)
        closure = np.zeros(c)
        burst = _noise_band(b, F1 * 0.5, F1 * 2.5) * 0.6
        burst *= np.exp(-np.arange(b) / (b * 0.5))  # decay (softer than before)
        if voicing > 0:
            burst += _voiced_source(b, F0_BASE) * voicing * 0.4
        # Light fade-out on the burst so it doesn't end on a step
        burst *= _envelope(b, 0.001, 0.008)
        wave = np.concatenate([closure, burst])
    else:
        wave = np.zeros(int(0.005 * SR))

    return wave.astype(np.float32)


# ˈ (primary stress) sets a one-shot flag for the next vowel; the others are skipped.
STRESS = "ˈ"
SKIP = set("ˌːʲʰ\"'")


def _crossfade_concat(chunks: list[np.ndarray], fade: float = CROSSFADE) -> np.ndarray:
    """Concatenate with raised-cosine crossfade — no clicks at phoneme boundaries."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = chunks[0].astype(np.float32)
    fade_n = int(fade * SR)
    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        n = min(fade_n, len(out), len(nxt))
        if n < 2:
            out = np.concatenate([out, nxt])
            continue
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)  # 0→1 raised cosine
        tail = out[-n:] * (1.0 - ramp) + nxt[:n] * ramp
        out = np.concatenate([out[:-n], tail, nxt[n:]])
    return out


def ipa_to_audio(ipa: str) -> np.ndarray:
    """IPA string → waveform. Honours ˈ stress (next vowel lengthened) + crossfades."""
    chunks: list[np.ndarray] = []
    next_stressed = False
    i = 0
    while i < len(ipa):
        ch = ipa[i]
        if ch == STRESS:
            next_stressed = True
            i += 1
            continue
        if ch in SKIP or ch.isspace():
            i += 1
            continue
        # Try digraph (e.g. "tʃ", "ts")
        sym = None
        if i + 1 < len(ipa):
            two = ipa[i:i + 2]
            if two in FORMANTS:
                sym = two
                i += 2
        if sym is None:
            sym = ch
            i += 1
        is_vowel = FORMANTS.get(sym, ("",))[0] == "V"
        chunks.append(render_phoneme(sym, stressed=(is_vowel and next_stressed)))
        if is_vowel:
            next_stressed = False
    if not chunks:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    return _crossfade_concat(chunks)


def circular_phase_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Mean (1 − cos(Δφ)) / 2 across channels → [0, 1]. 0 = identical, 1 = antiphase."""
    d = 1.0 - np.cos(p1 - p2)
    return float(np.clip(d.mean() / 2.0, 0.0, 1.0))


def complex_phase_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    """Envelope-weighted, per-channel phase distance.

    For each cochlear channel compute (1 − cos(Δφ)) / 2 — the local circular
    distance ∈ [0,1] — and average it across channels weighted by √(e1·e2)
    (geometric mean of the two envelopes, so a band that was quiet in either
    signal carries little weight). No saturation: small phase shifts give
    small distances, big shifts give big ones, all linearly mixed.
    """
    e1 = np.abs(c1)
    e2 = np.abs(c2)
    p1 = np.angle(c1)
    p2 = np.angle(c2)
    w = np.sqrt(e1 * e2)
    tot = float(w.sum())
    if tot < 1e-12:
        return 1.0
    local = 0.5 * (1.0 - np.cos(p1 - p2))   # per-channel ∈ [0,1]
    return float(np.clip(np.sum(w * local) / tot, 0.0, 1.0))


def envelope_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    """Channel-energy distance only — ignores phase. 1 − cosine on |envelope|.

    Tells us how the cochlear ENERGY PROFILE differs (which bands lit up at
    all), independent of when in cycle. Complements complex_phase_distance.
    """
    e1 = np.abs(c1)
    e2 = np.abs(c2)
    na = float(np.linalg.norm(e1))
    nb = float(np.linalg.norm(e2))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    sim = float(np.dot(e1, e2) / (na * nb))
    return float(np.clip(1.0 - sim, 0.0, 1.0))


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 1e-9 and nb > 1e-9) else 0.0


PROBES = {
    "PHONETIC":  [("дом","дым"),("кот","кит"),("мир","мор"),("дочь","ночь"),("сон","сын")],
    "SEMANTIC":  [("дом","здание"),("кот","кошка"),("мир","планета"),("человек","люди"),("идти","шагать")],
    "HOMOPHONE": [("кот","код"),("луг","лук"),("плод","плот"),("гриб","грипп")],
    "UNRELATED": [("дом","электрон"),("кот","философия"),("мир","велосипед")],
}

GROUP_COLOR = {
    "PHONETIC": "#1f77b4", "SEMANTIC": "#2ca02c",
    "HOMOPHONE": "#d62728", "UNRELATED": "#7f7f7f",
}


def phon(w: str) -> str:
    return phonemize([w], language="ru", backend="espeak",
                     with_stress=True, preserve_punctuation=True)[0].strip()


def write_wav(path: str, audio: np.ndarray) -> None:
    a = audio / (np.max(np.abs(audio)) + 1e-9) * 0.85
    wavfile.write(path, SR, (a * 32767).astype(np.int16))


def main():
    wav_dir = os.path.join(os.path.dirname(__file__), "g2p_wavs")
    os.makedirs(wav_dir, exist_ok=True)

    api_url = os.environ.get("BADDLE_LLM_URL", "http://localhost:1234")
    model = os.environ.get("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")
    api_key = os.environ.get("BADDLE_LLM_API_KEY", "")
    print(f"Embedder: {model} @ {api_url}")

    emb = APIEmbedder(api_url=api_url, model=model, api_key=api_key, timeout=60.0)
    audio_adapter = AudioPhaseAdapter(n_phases=8)
    cochlear = CochlearPhaseAdapter(n_channels=24, sr=SR)
    ensemble = PhonemeEnsemble(frame_dt=0.01)  # 100 Hz frame rate

    all_words = sorted({w for pairs in PROBES.values() for pair in pairs for w in pair})
    print(f"Encoding {len(all_words)} words …")
    vecs = emb.encode_batch(all_words)
    if vecs.shape[0] != len(all_words) or float(np.linalg.norm(vecs)) < 1e-6:
        print("Embedder gave no vectors — LM Studio down?")
        sys.exit(1)
    sem_vec = dict(zip(all_words, vecs))

    ipa: dict[str, str] = {}
    audio: dict[str, np.ndarray] = {}
    framed: dict[str, np.ndarray] = {}
    audio_phase: dict[str, np.ndarray] = {}
    coch_complex: dict[str, np.ndarray] = {}
    for w in all_words:
        ipa[w] = phon(w)
        audio[w] = ipa_to_audio(ipa[w])
        audio_phase[w] = audio_adapter.encode(audio[w])
        coch_complex[w] = cochlear.encode_complex(audio[w])
        framed[w] = cochlear.encode_complex_frames(audio[w], hop_ms=10.0)
        write_wav(os.path.join(wav_dir, f"{w}.wav"), audio[w])
    print(f"WAVs in {wav_dir}\n")

    # ── Phase 1: baseline — no learning, fresh K
    ensemble.reset_K()
    ens_pre: dict[str, np.ndarray] = {}
    for w in all_words:
        ens_pre[w] = ensemble.process(framed[w], learn=False)["final_phases"]
    K_initial = ensemble.dyn.K.copy()

    # ── Phase 2: train. Multiple epochs, shuffled per epoch (so the network
    # isn't biased by probe-order). Hebbian update on every frame.
    N_EPOCHS = 4
    LR = 0.0003
    rng = np.random.default_rng(11)
    print(f"Training {N_EPOCHS} epochs × {len(all_words)} words @ lr={LR} …")
    for ep in range(N_EPOCHS):
        order = list(all_words)
        rng.shuffle(order)
        for w in order:
            ensemble.process(framed[w], learn=True, lr=LR)
    K_trained = ensemble.dyn.K.copy()
    print(f"K |mean| {np.abs(K_initial).mean():.4f} → {np.abs(K_trained).mean():.4f}  "
          f"max {np.abs(K_initial).max():.4f} → {np.abs(K_trained).max():.4f}\n")

    # ── Phase 3: post-training measurement — frozen K
    ens_post: dict[str, np.ndarray] = {}
    for w in all_words:
        ens_post[w] = ensemble.process(framed[w], learn=False)["final_phases"]

    rows: list[tuple[str, str, str, float, float, float, float, float, float, float]] = []
    for group, pairs in PROBES.items():
        print(f"── {group}")
        for w1, w2 in pairs:
            p1, p2 = ipa[w1], ipa[w2]
            d_ipa = levenshtein(p1, p2) / max(len(p1), len(p2), 1)
            d_sem = 1.0 - cos_sim(sem_vec[w1], sem_vec[w2])
            d_ph8 = circular_phase_distance(audio_phase[w1], audio_phase[w2])
            d_ph24 = complex_phase_distance(coch_complex[w1], coch_complex[w2])
            d_env = envelope_distance(coch_complex[w1], coch_complex[w2])
            d_ens_pre = circular_phase_distance(ens_pre[w1], ens_pre[w2])
            d_ens_post = circular_phase_distance(ens_post[w1], ens_post[w2])
            rows.append((group, w1, w2, d_ipa, d_sem, d_ph8, d_ph24, d_env,
                         d_ens_pre, d_ens_post))
            print(f"  {w1:10s} ~ {w2:10s}  ipa={d_ipa:.3f}  sem={d_sem:.3f}  "
                  f"ens_pre={d_ens_pre:.3f}  ens_post={d_ens_post:.3f}")
        print()

    # Group means
    print("── means by group")
    print(f"  {'GROUP':10s}  {'ipa':>5s}  {'sem':>5s}  {'ph8':>5s}  {'env':>5s}  "
          f"{'pre':>5s}  {'post':>5s}  {'Δ':>6s}")
    for group in PROBES:
        gs = [r for r in rows if r[0] == group]
        if not gs:
            continue
        m_ipa = float(np.mean([r[3] for r in gs]))
        m_sem = float(np.mean([r[4] for r in gs]))
        m_ph8 = float(np.mean([r[5] for r in gs]))
        m_env = float(np.mean([r[7] for r in gs]))
        m_pre = float(np.mean([r[8] for r in gs]))
        m_post = float(np.mean([r[9] for r in gs]))
        print(f"  {group:10s}  {m_ipa:5.3f}  {m_sem:5.3f}  {m_ph8:5.3f}  {m_env:5.3f}  "
              f"{m_pre:5.3f}  {m_post:5.3f}  {m_post - m_pre:+6.3f}")

    cols = {
        "ipa": np.array([r[3] for r in rows]),
        "sem": np.array([r[4] for r in rows]),
        "ph8": np.array([r[5] for r in rows]),
        "ph24": np.array([r[6] for r in rows]),
        "env": np.array([r[7] for r in rows]),
        "pre": np.array([r[8] for r in rows]),
        "post": np.array([r[9] for r in rows]),
    }
    def pearson(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    print()
    for k in ("ph8", "env", "pre", "post"):
        print(f"  {k:6s} vs ipa = {pearson(cols[k], cols['ipa']):+.3f}   "
              f"{k:6s} vs sem = {pearson(cols[k], cols['sem']):+.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable ({exc}) — table only.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    panels = [
        ("ipa edit (normalised)",   3, 8, "ENSEMBLE PRE-train (no learning)  vs phoneme-edit", "ens_pre"),
        ("1 − cos(embedder)",       4, 8, "ENSEMBLE PRE-train  vs embedder",                   "ens_pre"),
        ("ipa edit (normalised)",   3, 9, "ENSEMBLE POST-train (Hebbian) vs phoneme-edit",     "ens_post"),
        ("1 − cos(embedder)",       4, 9, "ENSEMBLE POST-train  vs embedder",                  "ens_post"),
    ]
    for ax, (xlabel, xi, yi, title, ylabel) in zip(axes.flatten(), panels):
        for group, color in GROUP_COLOR.items():
            gs = [r for r in rows if r[0] == group]
            xs = [r[xi] for r in gs]
            ys = [r[yi] for r in gs]
            ax.scatter(xs, ys, c=color, s=90, label=group, edgecolors="black",
                       linewidths=0.5, alpha=0.85)
            for r in gs:
                ax.annotate(f"{r[1]}·{r[2]}", (r[xi], r[yi]), fontsize=7,
                            xytext=(4, 4), textcoords="offset points", color="#333")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=7)
    out = os.path.join(os.path.dirname(__file__), "phoneme_to_phases.png")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"\nScatter saved: {out}")


if __name__ == "__main__":
    main()
