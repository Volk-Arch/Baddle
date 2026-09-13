"""Hearing-resolution probe — does the cochlear front discriminate WORDS?

The «learned hearing» design (planning/learned-hearing.md) names the bottleneck
plainly: averaged timbre cannot tell words apart, and binding sound→meaning needs
a representation that DOES. Before touching the cochlear front we MEASURE what it
already carries (litmus: probe the vestige first — don't tune blind).

The current front encodes a heard word as SOUND_N_FRAMES=4 equal time-frames ×
24 ERB bands, compared by per-frame band-ENERGY profile (cochlear_sequence_
proximity). This asks: is that enough to (a) recognise the SAME word said again —
the «repeat» a binding loop keys on — while (b) telling DIFFERENT words apart,
hardest on minimal pairs (дом/том, кот/код, кот/ток)?

Method: speak each word through Piper (real RU speech) in several prosodic
variants (slow/normal/fast ruslan + irina — the «same word again» a learner must
recognise across voice/tempo), plus the formant symmetric-path render. Score every
utterance-pair with the substrate's OWN metrics at rising temporal resolution —
whole-signal timbre, then K equal frames for K∈{2,4,8,16}. Per resolution report:
  within-word vs between-word similarity · recognition accuracy (is an utterance's
  nearest neighbour the same word?) · d-prime separability · worst confusions ·
  the minimal-pair similarities.

Reading it: accuracy rising toward 1 at some K means the front already
discriminates at that resolution (build binding, don't enrich). Accuracy FLAT and
low across K means more equal-frames won't help — the bottleneck is deeper (phase,
or phoneme-aligned rather than equal-N segmentation). Run:

    python scripts/hearing_resolution_probe.py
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

from adapters.phase_cochlear import (
    CochlearPhaseAdapter,
    cochlear_proximity,
    cochlear_sequence_proximity,
)

SR = 22050

# Words chosen to stress discrimination: minimal pairs (one phoneme apart),
# an order swap (кот/ток — temporal), CVCV, and a spread of lengths + frequents.
WORDS = [
    "дом", "том", "ком", "лом", "сом",      # minimal: onset consonant
    "дам", "дым",                            # minimal: vowel (+дом above)
    "код", "кот", "ток",                     # final voicing + order swap
    "мама", "папа", "баба",                  # CVCV
    "привет", "спасибо", "реальность",       # longer
    "игорь", "да", "нет",                    # frequents / name
]

# Pairs we expect to be hardest — printed explicitly so the failure mode is visible.
MINIMAL_PAIRS = [
    ("дом", "том"), ("дом", "ком"), ("дом", "дым"), ("дом", "дам"),
    ("кот", "код"), ("кот", "ток"), ("том", "ком"), ("мама", "папа"),
]


def _resample(x: np.ndarray, sr_in: int) -> np.ndarray:
    if sr_in == SR or x.size < 2:
        return np.asarray(x, dtype=float)
    from scipy.signal import resample
    return np.asarray(resample(x, int(round(x.size * SR / sr_in))), dtype=float)


def _utterances() -> list[tuple[str, str, np.ndarray]]:
    """(word, voice-label, waveform) — several prosodic variants per word.

    Real Piper speech when present (the signal baddle actually hears) across two
    speakers + three tempos = the «same word again» variation a learner must see
    through; the formant render is the symmetric text→audio path. Falls back to
    formant-only if Piper is absent so the probe still runs."""
    from process import piper_voice
    from process.piper_voice import synthesize as _piper_say

    def text_to_audio(text, **_kw):
        return _piper_say(text)[1]

    have_piper = piper_voice.available("ruslan")
    out: list[tuple[str, str, np.ndarray]] = []
    for w in WORDS:
        if have_piper:
            for f0, rate, tag in [(110.0, 0.9, "rus-slow"),
                                  (120.0, 1.0, "rus"),
                                  (135.0, 1.1, "rus-fast")]:
                sr, x = piper_voice.synthesize(w, f0=f0, rate=rate, voice="ruslan")
                out.append((w, tag, _resample(x, sr)))
            if piper_voice.available("irina"):
                sr, x = piper_voice.synthesize(w, voice="irina")
                out.append((w, "irina", _resample(x, sr)))
        # formant symmetric-path render (always — it's what text→audio feeds cochlea)
        out.append((w, "piper", np.asarray(text_to_audio(w), dtype=float)))
    return out


def _modes(adapter: CochlearPhaseAdapter):
    """Resolution name → (signature(wav) → array, sim(a, b) → float).

    whole = whole-signal envelope timbre (the averaging the design says fails);
    frames-K = K equal time-slices compared by per-frame energy profile (the
    current front is frames-4). Rising K = finer temporal resolution."""
    def whole(wav):
        return adapter.encode_complex(wav)

    # Safe equal-N framing: pad a frame shorter than the gammatone impulse with
    # silence so the bank doesn't broadcast-fail. (The shipped encode_complex_framed
    # itself ValueError's here — equal-N on a short word at large K splits below the
    # 0.04 s impulse; a real limit if we ever raise SOUND_N_FRAMES.)
    ir_len = max(len(ir) for ir in adapter._impulses)

    def framed(k):
        def f(wav):
            x = np.asarray(wav, dtype=float).reshape(-1)
            bounds = np.linspace(0, len(x), k + 1, dtype=int)
            out = np.zeros(k * adapter.n_channels, dtype=np.complex128)
            for fr in range(k):
                chunk = x[bounds[fr]:bounds[fr + 1]]
                if len(chunk) < 2:
                    continue
                if len(chunk) < ir_len:
                    chunk = np.pad(chunk, (0, ir_len - len(chunk)))
                c = adapter.encode_complex(chunk)
                out[fr * adapter.n_channels:(fr + 1) * adapter.n_channels] = c
            return out
        return f

    modes = {"whole(timbre)": (whole, cochlear_proximity)}
    for k in (2, 4, 8, 16):
        name = f"frames-{k}" + ("  ← current" if k == 4 else "")
        modes[name] = (framed(k), lambda a, b, _k=k: cochlear_sequence_proximity(a, b, _k))
    return modes


def _framed_2d(adapter, wav, k):
    """Safe equal-N framing → (k, n_channels) complex (pads short frames)."""
    ir_len = max(len(ir) for ir in adapter._impulses)
    x = np.asarray(wav, dtype=float).reshape(-1)
    bounds = np.linspace(0, len(x), k + 1, dtype=int)
    out = np.zeros((k, adapter.n_channels), dtype=np.complex128)
    for f in range(k):
        chunk = x[bounds[f]:bounds[f + 1]]
        if len(chunk) < 2:
            continue
        if len(chunk) < ir_len:
            chunk = np.pad(chunk, (0, ir_len - len(chunk)))
        out[f] = adapter.encode_complex(chunk)
    return out


def _log_shape(mag_frames):
    """(T, n_bands) band-envelope → log-mel SHAPE: log compression + per-frame
    cepstral-mean subtraction, so what's left is the spectral SHAPE (which bands
    are relatively loud = the formant pattern), with overall loudness removed —
    the discriminating cue energy-cosine drops."""
    logm = np.log1p(np.asarray(mag_frames) * 1000.0)
    if logm.size == 0:
        return logm
    return logm - logm.mean(axis=1, keepdims=True)


def _shape_equalN(adapter, wav, k):
    return _log_shape(np.abs(_framed_2d(adapter, wav, k)))


def _shape_seq_sim(A, B):
    """Mean per-frame cosine of two equal-N shape sequences (shape, not energy)."""
    A, B = np.asarray(A), np.asarray(B)
    if A.shape != B.shape or A.size == 0:
        return 0.0
    sims = []
    for a, b in zip(A, B):
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            continue
        sims.append(float(a @ b) / (na * nb))
    return float(np.mean(sims)) if sims else 0.0


def _shape_natural(adapter, wav, hop_ms=10.0):
    """Natural-rate (T, n_bands) log-mel shape sequence, silent frames dropped —
    a phoneme-paced sequence for DTW (no forced equal-N alignment)."""
    frames = adapter.encode_complex_frames(wav, hop_ms=hop_ms)  # (T, n_ch) complex
    if frames.shape[0] == 0:
        return np.zeros((0, adapter.n_channels))
    mag = np.abs(frames)
    energy = mag.sum(axis=1)
    keep = energy > 0.2 * float(energy.max() or 1.0)        # drop near-silent frames
    mag = mag[keep] if keep.any() else mag
    return _log_shape(mag)


def _dtw_sim(A, B, band_frac=0.25):
    """1 − normalised DTW cost between two shape sequences (cosine local cost,
    Sakoe-Chiba band). Time-warps differently-paced utterances into alignment —
    the equal-N mis-alignment removed. Higher = more alike."""
    A, B = np.asarray(A), np.asarray(B)
    Ta, Tb = len(A), len(B)
    if Ta == 0 or Tb == 0:
        return 0.0
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    C = 1.0 - An @ Bn.T                                     # cosine distance (Ta, Tb)
    band = max(int(band_frac * max(Ta, Tb)), abs(Ta - Tb) + 1)
    D = np.full((Ta + 1, Tb + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, Ta + 1):
        lo = max(1, i - band)
        hi = min(Tb, i + band)
        for j in range(lo, hi + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return 1.0 - float(D[Ta, Tb]) / (Ta + Tb)


def _stats(words, sigs, sim_fn):
    """Within/between similarity, recognition accuracy, d-prime, confusions."""
    n = len(words)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s = float(sim_fn(sigs[i], sigs[j]))
            M[i, j] = M[j, i] = s
    np.fill_diagonal(M, -np.inf)

    within, between = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (within if words[i] == words[j] else between).append(M[i, j])
    within = np.asarray(within, dtype=float)
    between = np.asarray(between, dtype=float)

    # Recognition: is each utterance's nearest neighbour the same word?
    correct = sum(words[int(np.argmax(M[i]))] == words[i] for i in range(n))
    acc = correct / n

    mu_w, mu_b = float(within.mean()), float(between.mean())
    pooled = float(np.sqrt(0.5 * (within.var() + between.var()))) or 1e-9
    dprime = (mu_w - mu_b) / pooled

    # Worst confusions: different-word pairs scored highest (averaged per word-pair).
    pair_sims: dict[tuple[str, str], list[float]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if words[i] != words[j]:
                key = tuple(sorted((words[i], words[j])))
                pair_sims.setdefault(key, []).append(M[i, j])
    worst = sorted(((np.mean(v), k) for k, v in pair_sims.items()), reverse=True)[:6]
    return {"mu_w": mu_w, "mu_b": mu_b, "acc": acc, "dprime": dprime,
            "worst": worst, "pair_sims": pair_sims, "M": M}


def main() -> None:
    print("=== Hearing-resolution probe — can the cochlear front tell WORDS apart? ===\n")
    utts = _utterances()
    words = [u[0] for u in utts]
    labels = [u[1] for u in utts]
    wavs = [u[2] for u in utts]
    n_variants = sum(1 for w, _, _ in utts if w == WORDS[0])
    print(f"{len(WORDS)} words × ~{n_variants} variants = {len(utts)} utterances "
          f"({'Piper real speech + formant' if 'rus' in labels else 'formant only'})")
    print(f"variants per word: {sorted(set(l for w, l, _ in zip(words, labels, wavs) if True))}\n")

    adapter = CochlearPhaseAdapter(sr=SR)
    modes = _modes(adapter)

    # Pre-encode once per mode, then score.
    print(f"{'resolution':<20} {'within':>8} {'between':>8} {'gap':>7} "
          f"{'recog-acc':>10} {'d-prime':>8}")
    print("-" * 64)
    results = {}
    for name, (sig_fn, sim_fn) in modes.items():
        sigs = [sig_fn(w) for w in wavs]
        st = _stats(words, sigs, sim_fn)
        results[name] = st
        print(f"{name:<20} {st['mu_w']:>8.3f} {st['mu_b']:>8.3f} "
              f"{st['mu_w'] - st['mu_b']:>7.3f} {st['acc']*100:>9.0f}% {st['dprime']:>8.2f}")

    # Shape modes (spectral FORM, loudness removed) on the same equal-N frames —
    # isolates «shape vs energy» without changing alignment.
    for k in (4, 8):
        sigs = [_shape_equalN(adapter, w, k) for w in wavs]
        st = _stats(words, sigs, _shape_seq_sim)
        results[f"shape-{k}"] = st
        print(f"{'shape-' + str(k) + ' (form)':<20} {st['mu_w']:>8.3f} {st['mu_b']:>8.3f} "
              f"{st['mu_w'] - st['mu_b']:>7.3f} {st['acc']*100:>9.0f}% {st['dprime']:>8.2f}")

    # Detail on the current front (frames-4) — where it actually confuses words.
    cur = next(k for k in results if k.startswith("frames-4"))
    st = results[cur]
    print(f"\n--- {cur.strip()}: worst cross-word confusions (mean sim, diff words) ---")
    for s, (a, b) in st["worst"]:
        print(f"   {a:>10} ~ {b:<10} {s:.3f}")

    print(f"\n--- minimal pairs at {cur.strip()} (between-word — want LOW) ---")
    ps = st["pair_sims"]
    for a, b in MINIMAL_PAIRS:
        key = tuple(sorted((a, b)))
        v = ps.get(key)
        if v:
            print(f"   {a:>6} ~ {b:<6} {np.mean(v):.3f}")

    # Single-speaker cut — the real scenario is ONE listener (Igor), so speaker-
    # invariance isn't required; this is the softer, fairer bar: same voice (ruslan),
    # only tempo varies. If the front discriminates anywhere, it's here.
    ss_idx = [i for i, l in enumerate(labels) if l in ("rus-slow", "rus", "rus-fast")]
    ss_words = [words[i] for i in ss_idx]
    print(f"\n--- single-speaker cut (ruslan, varied tempo only — {len(ss_idx)} utts) ---")
    print(f"{'resolution':<20} {'within':>8} {'between':>8} {'gap':>7} {'recog-acc':>10}")
    for name in ("whole(timbre)", cur):
        sig_fn, sim_fn = modes[name]
        sigs = [sig_fn(wavs[i]) for i in ss_idx]
        st_ss = _stats(ss_words, sigs, sim_fn)
        print(f"{name.strip():<20} {st_ss['mu_w']:>8.3f} {st_ss['mu_b']:>8.3f} "
              f"{st_ss['mu_w'] - st_ss['mu_b']:>7.3f} {st_ss['acc']*100:>9.0f}%")

    # Shape + DTW on natural 10 ms frames — removes BOTH energy-cosine and the
    # equal-N mis-alignment (time-warps differently-paced words into register).
    # The «poor man's ASR» matcher, still entirely from the existing 24 ERB bands.
    # O(T²)/pair, so on a per-word subset (ruslan tempos + irina).
    dtw_idx = [i for i, l in enumerate(labels)
               if l in ("rus-slow", "rus", "rus-fast", "irina")]
    dtw_words = [words[i] for i in dtw_idx]
    seqs = [_shape_natural(adapter, wavs[i]) for i in dtw_idx]
    st_dtw = _stats(dtw_words, seqs, _dtw_sim)
    results["shape+DTW"] = st_dtw
    print(f"\n--- shape + DTW (natural 10 ms frames, time-aligned — {len(dtw_idx)} utts) ---")
    print(f"{'within':>8} {'between':>8} {'gap':>7} {'recog-acc':>10} {'d-prime':>8}")
    print(f"{st_dtw['mu_w']:>8.3f} {st_dtw['mu_b']:>8.3f} {st_dtw['mu_w'] - st_dtw['mu_b']:>7.3f} "
          f"{st_dtw['acc']*100:>9.0f}% {st_dtw['dprime']:>8.2f}")
    print("   worst cross-word confusions (diff words, want LOW):")
    for s, (a, b) in st_dtw["worst"][:6]:
        print(f"      {a:>10} ~ {b:<10} {s:.3f}")
    print("   minimal pairs (want LOW vs within):")
    for a, b in MINIMAL_PAIRS:
        v = st_dtw["pair_sims"].get(tuple(sorted((a, b))))
        if v:
            print(f"      {a:>6} ~ {b:<6} {np.mean(v):.3f}")

    print("\n--- reading ---")
    best = max(results.items(), key=lambda kv: kv[1]["acc"])
    print(f"   best recognition: {best[0].strip()} @ {best[1]['acc']*100:.0f}% accuracy")
    accs = [results[k]["acc"] for k in results if k.startswith("frames-")]
    rising = len(accs) >= 2 and accs[-1] > accs[0] + 0.1
    print("   accuracy RISES with more frames → finer temporal resolution helps "
          "(enrich = raise SOUND_N_FRAMES)" if rising else
          "   accuracy ~FLAT across frame counts → more equal-frames won't help; "
          "bottleneck is deeper (phase / phoneme-aligned segmentation)")


if __name__ == "__main__":
    main()
