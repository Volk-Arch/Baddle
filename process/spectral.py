"""Spectral decomposition — FFT lens over substrate's oscillatory layers.

Workstream b в `docs/diffusion-paradigm.md`. Pure functions over already-
buffered phase / body time-series. Composes existing primitives (`numpy.fft`
over windowed buffers) — no new state mechanic.

Useful в both additive и subtractive frame: gives substrate spectral self-
view (which carrier wavelengths dominate, where coupling locks, body's
autonomic band balance). Ships independently — gates nothing.

`body_spectrum(buffer)` — temporal FFT over body[3] rolling buffer.
`cortical_spectrum(phases)` — spatial FFT over N=64 cortical phase ring.
`phase_locking_value(a, b)` — coupling strength between two phase series.
"""

from __future__ import annotations

import math

import numpy as np


# ── Tunables (data parameter table в diffusion-paradigm.md § b) ────────

# Rolling buffer of body snapshots — 200 ticks (~40 s @ 5 Hz tick rate).
# Lower bound 0.04 Hz LF band needs ≥ 25 s window.
BODY_BUFFER_SIZE = 200

# Sample interval per body tick (loop dt). 5 Hz default → 0.2 s.
BODY_SAMPLE_DT = 0.2

# Min buffer fill before spectrum is meaningful — Hann window + ≥ 4 cycles
# of slowest band of interest.
BODY_MIN_SAMPLES = 32


# Standard autonomic bands (Hz). HRV literature convention.
_BANDS = (
    ("VLF", 0.0, 0.04),
    ("LF",  0.04, 0.15),
    ("HF",  0.15, 0.4),
)


def _band_powers(spectrum: np.ndarray, freqs: np.ndarray) -> dict:
    """Sum spectral power в the 3 autonomic bands + identify peak freq."""
    out: dict[str, float] = {}
    for name, lo, hi in _BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = float(spectrum[mask].sum())
    out["peak"] = float(freqs[int(np.argmax(spectrum))])
    return out


def body_spectrum(body_buffer: np.ndarray) -> dict:
    """Temporal FFT over the body[3] rolling buffer.

    `body_buffer` shape `(N, 3)` — N последних body snapshots (breath /
    hr / typing — V2 body axes). Hann window suppresses spectral leakage.

    Returns per-axis VLF / LF / HF band powers + peak frequency. Empty /
    too-short buffer → empty band dicts.
    """
    arr = np.asarray(body_buffer, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < BODY_MIN_SAMPLES or arr.shape[1] < 3:
        empty = {"VLF": 0.0, "LF": 0.0, "HF": 0.0, "peak": 0.0}
        return {"breath": dict(empty), "hr": dict(empty), "typing": dict(empty)}
    n = arr.shape[0]
    window = np.hanning(n)[:, None]
    spectrum = np.abs(np.fft.rfft(arr * window, axis=0))
    freqs = np.fft.rfftfreq(n, d=BODY_SAMPLE_DT)
    return {
        "breath": _band_powers(spectrum[:, 0], freqs),
        "hr":     _band_powers(spectrum[:, 1], freqs),
        "typing": _band_powers(spectrum[:, 2], freqs),
    }


def coherence_spectrum(coherence: np.ndarray) -> dict:
    """Temporal FFT over the body-coherence (Kuramoto order-parameter) rolling series —
    the substrate's EMERGENT «processing rhythm»: how fast body coherence rises and falls.
    Same dt as `body_spectrum`. DC-removed (coherence sits ~0.5-1.0; the mean would dwarf
    the rhythm). This is Baddle's analog of the thalamic «active-processing» gamma — a
    frequency that EMERGES from the Kuramoto process, not a set band. Returns VLF/LF/HF
    band powers + peak frequency (Hz); too-short buffer → zeros."""
    arr = np.asarray(coherence, dtype=float)
    if arr.ndim != 1 or arr.shape[0] < BODY_MIN_SAMPLES:
        return {"VLF": 0.0, "LF": 0.0, "HF": 0.0, "peak": 0.0}
    n = arr.shape[0]
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft((arr - arr.mean()) * window))
    freqs = np.fft.rfftfreq(n, d=BODY_SAMPLE_DT)
    return _band_powers(spectrum, freqs)


# thought_form readout thresholds — the FORM the substrate notices in its OWN
# R-trajectory. Absolute (like the clarity bars), calibrated by probe/dialogue.
_FORM_STILL_STD = 0.03      # below this, R barely moves — a steady form
_FORM_RHYTHM_FLOOR = 0.55   # one band carrying > this share = a dominant rhythm

# Metacognition DEPTH — how many samples back the wave compares to itself (the
# lowest rung of the self-distance ladder). The WINDOW is the «глубина»: a wider lag
# accumulates more drift, so it catches larger / slower shifts (more to self-reason
# about); a narrow one flags only abrupt jolts (shallow, cat-like meta). Counted in
# body ticks, NOT the raw 200 ms tick — adjacent ticks barely decorrelate under
# denoising, so the «moment» rung looks back ~2 s of dynamics, not one frame.
_META_DEPTH_TICKS = 10      # ~2 s @ 5 Hz — the body rung of self-comparison


def thought_form(coh_history) -> dict:
    """Second-order coherence — the FORM of thinking, read off the TRAJECTORY of the
    first-order order parameter R(t), not the content. Metacognition as a coherence
    OVER the coherence: is the rhythm of thinking steady, looping, or formless?

    Nested + retrospective BY CONSTRUCTION — the input is the recent window
    (`wave_observer._coh_history`), never the live instant: true simultaneous
    self-observation is impossible (observer-changes-observed), so the slow read
    spans a window of the fast (theta-over-gamma in the literature). `clarity`
    (R×distinctness) is the degenerate INSTANT of this; thought_form reads the SHAPE
    over time. Composes existing primitives — the R-trajectory's spectral flatness
    + the divergence-stuck detector + the trajectory's own spread — no new mechanism.

    Returns {movement, regularity, stuck, label}:
      - movement   — std of R over the window (is the form moving at all),
      - regularity — spectral concentration of R's rhythm (one band dominates →
                     steady processing rhythm; flat → formless churn),
      - stuck      — sustained-low coherence (looping / frozen),
      - label      — RU readout of the FORM the substrate notices about itself.
    """
    arr = np.asarray(coh_history, dtype=float)
    if arr.ndim != 1 or arr.shape[0] < BODY_MIN_SAMPLES:
        return {"movement": 0.0, "regularity": 0.0, "stuck": False, "label": "—"}
    n = arr.shape[0]
    movement = float(arr.std())
    # Regularity = spectral PEAKEDNESS of R's trajectory (1 − Wiener flatness):
    # a dominant rhythm (sin-like) → peaky spectrum → high; white churn → flat → low.
    # (Band-share was too coarse — 3 wide bands can't tell rhythm from chaos.)
    d = (arr - arr.mean()) * np.hanning(n)
    power = (np.abs(np.fft.rfft(d)) ** 2)[1:]   # drop DC bin (offset, not rhythm)
    if power.sum() < 1e-12:
        regularity = 0.0
    else:
        geo = float(np.exp(np.mean(np.log(power + 1e-12))))
        regularity = float(max(0.0, min(1.0, 1.0 - geo / (float(power.mean()) + 1e-12))))
    from core.phase_dynamics import is_divergence_stuck
    stuck = bool(is_divergence_stuck(list(arr)))
    if stuck:
        label = "по кругу"        # looping / frozen — sustained low coherence
    elif movement < _FORM_STILL_STD:
        label = "ровно"           # steady — the form barely moves
    elif regularity > _FORM_RHYTHM_FLOOR:
        label = "ритмично"        # one dominant rhythm — the form flows steadily
    else:
        label = "расфокус"        # flat spectrum — formless churn
    return {
        "movement": round(movement, 3),
        "regularity": round(regularity, 3),
        "stuck": stuck,
        "label": label,
    }


def self_distance(buffer, window: int) -> float:
    """Delayed self-comparison — the wave NOW vs the substrate's OWN wave `window`
    samples ago: `1 − circular_similarity(latest, latest−window)`.

    `circular_similarity` is the Kuramoto order parameter of the phase DIFFERENCE, so
    this reads ≈0 when the collective dynamics flowed unchanged (every oscillator
    advanced TOGETHER — the difference vector stays locked → «ровно течёт») and rises
    toward 1 when the form diverged from itself across the lag (the oscillators
    decohered → «что-то сильное произошло»). Self-referential active inference:
    prediction = the substrate's own wave delayed by W, observation = the wave now.

    `window` IS the DEPTH of metacognition. Buffer-agnostic BY CONSTRUCTION — the SAME
    readout runs over the body buffer (a moment), the chem trajectory (minutes), or
    dated episodes (a year): one ladder of self-comparison, the lower rungs reading
    FORM, the upper rungs reading how far the felt-self has drifted from its past.

    0.0 when the buffer can't look `window` back (cold start) or the shapes mismatch.
    """
    if window < 1 or len(buffer) <= window:
        return 0.0
    from core.phase_memory import circular_similarity
    now = np.asarray(buffer[-1], dtype=float)
    past = np.asarray(buffer[-1 - window], dtype=float)
    if now.shape != past.shape or now.size == 0:
        return 0.0
    return float(1.0 - circular_similarity(now, past))


def cortical_spectrum(phases: np.ndarray) -> dict:
    """Spatial FFT over N=64 cortical phase ring.

    Represents each unit as `exp(i·phi)` on the unit circle, runs FFT
    across the ring (spatial axis), and reports:

      - `peak_freq` — dominant spatial wavelength index (1..N/2).
        High = fine-grained pattern; low = coarse field.
      - `power_top3` — top-3 spatial-frequency powers (descending).
      - `uniformity` — std/mean ratio of the power spectrum. Low =
        flat / no structure; high = sharply peaked structure.

    DC bin (mean direction) dropped — captures uniform offset, not
    structure.
    """
    arr = np.asarray(phases, dtype=float)
    if arr.size < 2:
        return {"peak_freq": 0, "power_top3": [0.0, 0.0, 0.0], "uniformity": 0.0}
    complex_field = np.exp(1j * arr)
    spectrum = np.fft.fft(complex_field)
    half = arr.size // 2
    power = (np.abs(spectrum[1:half + 1]) ** 2).astype(float)
    if power.size == 0:
        return {"peak_freq": 0, "power_top3": [0.0, 0.0, 0.0], "uniformity": 0.0}
    peak_idx = int(np.argmax(power)) + 1   # +1 because we dropped DC bin
    top3 = sorted([float(x) for x in power], reverse=True)[:3]
    while len(top3) < 3:
        top3.append(0.0)
    mean_p = float(power.mean())
    uniformity = float(power.std() / mean_p) if mean_p > 0 else 0.0
    return {
        "peak_freq": peak_idx,
        "power_top3": top3,
        "uniformity": uniformity,
    }


def phase_locking_value(
    phases_a: np.ndarray, phases_b: np.ndarray,
) -> float:
    """Phase Locking Value (PLV) ∈ [0, 1] — coupling strength between
    two oscillatory phase series. 1 = perfect lock, 0 = independent.

    `|⟨exp(i·(φ_a − φ_b))⟩|`. Standard в neuroscience cross-spectral
    coupling literature.
    """
    a = np.asarray(phases_a, dtype=float)
    b = np.asarray(phases_b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.abs(np.mean(np.exp(1j * (a - b)))))


# ── Resonance analyzer — human ↔ baddle on one log-frequency axis ───────────
# A spectrum-analyzer view (audio-app aesthetic: live curve + marked maxima) over
# the substrate's WHOLE temporal spectrum — ~6 decades on a log axis so nothing
# collapses (Stage 2):
#   timewaves (недельный 1.6e-6 · суточный 1.2e-5 · 90-мин 1.9e-4 Hz, analytic
#   pure tones — known periods, no FFT) · mood/chem drift ~1e-3..1e-2 (slow buffer
#   FFT) · breath ~0.1-0.4 · heart ~0.8-2 · cortical «thinking» up toward the tick
#   Nyquist 2.5 Hz (the high band — the cortical resonator advances ~N(0,0.4)
#   rad/tick + coupling, faster than the body rhythms). 5 Hz tick → 2.5 Hz is a
#   HARD ceiling (no «gamma»). The human only carries signal in the BIO band
#   (RR → breath+heart); resonance is read where the two traces OVERLAP — the slow
#   + thinking bands are baddle's solo self-portrait.
SPEC_FMIN = 1e-6          # Hz — infradian (7-day) end
SPEC_FMAX = 2.5           # Hz — tick Nyquist (5 Hz tick)
SPEC_BINS = 160           # log-spaced display bins over ~6.4 decades
SPEC_BIO_FMIN = 0.05      # Hz — start of the bio/resonance band (UI highlight)
_BREATH_BAND = (0.08, 0.45)
_HEART_BAND = (0.6, 2.5)
_THINK_BAND = (0.1, 2.5)      # cortical «thinking» peak search (the high band)
_SLOW_BAND = (3e-4, 0.03)     # mood/chem drift peak search
_THINK_SMEAR_DECADES = 0.04   # log-space Gaussian width per cortical oscillator
_TONE_SMEAR_DECADES = 0.03    # sharp tone width for analytic timewave lines
_TONE_DISPLAY_FLOOR = 0.4     # display height of the analytic timewave markers —
#                               a FIXED faint reference (max-overlay, not summed),
#                               so they don't bounce when the live bands rescale.

# Analytic timewave frequencies — mirror core.timewaves.TimeWaves.PERIODS_SEC
# (physical constants of biology, not tuning). Always-running pure tones; placed
# as sharp lines, no FFT needed (a 40s buffer can't see a 7-day rhythm).
_TIMEWAVES_HZ = {
    "infradian": 1.0 / (7 * 24 * 3600),   # ~1.65e-6 — weekly
    "circadian": 1.0 / (24 * 3600),       # ~1.16e-5 — daily
    "ultradian": 1.0 / (90 * 60),         # ~1.85e-4 — 90-min focus/rest
}


def log_freq_grid(
    fmin: float = SPEC_FMIN, fmax: float = SPEC_FMAX, n: int = SPEC_BINS,
) -> np.ndarray:
    """Log-spaced frequency grid (Hz) — the analyzer's x-axis. Log so every
    decade gets equal width: heart (~1 Hz) and the slow end don't collapse."""
    return np.logspace(np.log10(fmin), np.log10(fmax), n)


def _to_grid(freqs: np.ndarray, power: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate a linear-FFT (freqs, power) onto the log grid; 0 outside range."""
    if freqs.size == 0 or power.size == 0:
        return np.zeros_like(grid)
    return np.interp(grid, freqs, power, left=0.0, right=0.0)


def _norm(x: np.ndarray) -> np.ndarray:
    """Scale to peak 1 (display-friendly; magnitude is not the signal here)."""
    m = float(np.max(x)) if x.size else 0.0
    return (x / m) if m > 0 else x


def _rr_tachogram_spectrum(rr_ms: np.ndarray, fs: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """HRV tachogram FFT — the human breath/RSA spectrum. RR series interpolated
    to uniform `fs`, detrended, Hann-windowed. Peak in the HF band ≈ breathing."""
    rr = np.asarray(rr_ms, dtype=float)
    if rr.size < 10:
        return np.zeros(0), np.zeros(0)
    t = np.cumsum(rr) / 1000.0
    total = float(t[-1])
    n = int(total * fs)
    if n < 10:
        return np.zeros(0), np.zeros(0)
    tu = np.linspace(0.0, total, n)
    interp = np.interp(tu, t, rr)
    # Linear detrend — a baseline shift (e.g. HR drifting up) is a ramp that mean-
    # subtraction leaves behind; its VLF leakage swamps the breath band. Subtract
    # the linear fit so the breath/RSA peak stands out (standard HRV practice).
    idx = np.arange(n)
    interp = interp - np.polyval(np.polyfit(idx, interp, 1), idx)
    spec = np.abs(np.fft.rfft(interp * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, spec


def _gaussian_bump(grid: np.ndarray, f0: float, decades: float = 0.05) -> np.ndarray:
    """A log-space Gaussian peak at `f0` — the heart is best shown as its RATE
    (a marked tone), not an FFT peak: the beat carrier is frequency-modulated by
    breathing (RSA), so its FFT smears into sidebands. The rate is exact."""
    if not f0 or f0 <= 0.0:
        return np.zeros_like(grid)
    return np.exp(-0.5 * ((np.log10(grid) - math.log10(f0)) / decades) ** 2)


def _cortical_thinking(
    velocities: np.ndarray, activation: np.ndarray, grid: np.ndarray, dt: float = 0.2,
) -> np.ndarray:
    """Baddle's «thinking» band — the cortical resonator's REALIZED per-unit
    frequencies (|Δphase|/tick → Hz), each smeared as a log-space Gaussian and
    weighted by current activation (suppressed units contribute less). Honest +
    alive: it's the actual oscillator velocities right now, not a fixed table."""
    v = np.abs(np.asarray(velocities, dtype=float))
    f = v / (2.0 * np.pi) / dt
    a = np.asarray(activation, dtype=float)
    if a.shape != f.shape:
        a = np.ones_like(f)
    dens = np.zeros_like(grid)
    log_grid = np.log10(grid)
    for fi, ai in zip(f, a):
        if fi <= 0.0 or ai <= 0.0:
            continue
        dens += ai * np.exp(
            -0.5 * ((log_grid - np.log10(fi)) / _THINK_SMEAR_DECADES) ** 2
        )
    return dens


def _timewave_tones(grid: np.ndarray) -> np.ndarray:
    """The always-running circadian / ultradian / infradian rhythms as sharp pure
    tones at their known frequencies (analytic — a 40s buffer can't FFT a 7-day
    wave, but we know its period exactly)."""
    out = np.zeros_like(grid)
    for hz in _TIMEWAVES_HZ.values():
        out += _gaussian_bump(grid, hz, decades=_TONE_SMEAR_DECADES)
    return out


def slow_spectrum(chem_traj, grid: np.ndarray) -> np.ndarray:
    """Mood/chem drift band — FFT the chem trajectory (5 axes, linear-detrended,
    summed) over its wall-clock samples interpolated to a uniform grid. The
    substrate's slow chemical weather (~1e-3..1e-2 Hz). Needs a long buffer
    (minutes of run-time); cold start → ~zero. Returns power on `grid`."""
    traj = list(chem_traj)[-4096:] if chem_traj is not None else []
    if len(traj) < 32:
        return np.zeros_like(grid)
    ts = np.asarray([t for t, _ in traj], dtype=float)
    chem = np.asarray([c for _, c in traj], dtype=float)
    total = float(ts[-1] - ts[0])
    if total <= 0.0 or chem.ndim != 2:
        return np.zeros_like(grid)
    n = chem.shape[0]
    tu = np.linspace(ts[0], ts[-1], n)
    fs = (n - 1) / total
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    win = np.hanning(n)
    idx = np.arange(n)
    acc = np.zeros(freqs.shape)
    for k in range(chem.shape[1]):
        x = np.interp(tu, ts, chem[:, k])
        x = x - np.polyval(np.polyfit(idx, x, 1), idx)   # linear detrend per axis
        acc = acc + np.abs(np.fft.rfft(x * win))
    return _to_grid(freqs, acc, grid)


def _peak_in_band(
    grid: np.ndarray, power: np.ndarray, lo: float, hi: float,
    floor: float = 0.12,
) -> float | None:
    """Frequency of the dominant maximum within [lo, hi] — None if nothing rises
    above `floor` (no real peak there). `power` assumed peak-normalized."""
    if grid.size == 0 or power.size == 0:
        return None
    mask = (grid >= lo) & (grid <= hi)
    if not np.any(mask):
        return None
    idx = np.where(mask)[0]
    sub = power[idx]
    j = int(np.argmax(sub))
    if float(sub[j]) < floor:
        return None
    return float(grid[idx[j]])


def human_spectrum(rr_ms, grid: np.ndarray | None = None) -> dict:
    """Human rhythm spectrum on the log grid + breath/heart peaks, from the RR
    buffer. breath = HRV tachogram FFT (RSA shape); heart = mean HR rate (exact,
    drawn as a marked tone — see `_gaussian_bump`)."""
    grid = log_freq_grid() if grid is None else grid
    rr = np.asarray(list(rr_ms), dtype=float) if rr_ms is not None else np.zeros(0)
    breath = _norm(_to_grid(*_rr_tachogram_spectrum(rr), grid))
    heart_hz = (1000.0 / float(np.mean(rr))) if rr.size >= 10 else None
    if heart_hz is not None and not (_HEART_BAND[0] <= heart_hz <= _HEART_BAND[1]):
        heart_hz = None
    heart = _gaussian_bump(grid, heart_hz)
    power = _norm(breath + heart)
    return {
        "power": [round(float(v), 4) for v in power],
        "peaks": {
            "breath": _peak_in_band(grid, breath, *_BREATH_BAND),
            "heart": heart_hz,
        },
        "has_signal": bool(rr.size >= 10),
    }


def _in_band(f: float | None, band: tuple[float, float]) -> float | None:
    return f if (f and band[0] <= f <= band[1]) else None


def baddle_spectrum(
    breath_hz: float | None, heart_hz: float | None,
    cortical_velocities=None, cortical_activation=None,
    chem_traj=None, grid: np.ndarray | None = None, dt: float = BODY_SAMPLE_DT,
) -> dict:
    """Baddle's whole temporal spectrum on the log grid (~6 decades) + peaks.
    timewaves = analytic pure tones (circadian/ultradian/infradian); mood = chem
    drift FFT (`slow_spectrum`); breath/heart = the chem-driven EXPRESSED rate
    (`bio_rhythm` — the living heart the avatar beats at, tracks the human through
    Path B; the raw body-phase buffer is a DC-dominated sawtooth, useless as a
    spectrum), drawn as marked tones; thinking = the cortical resonator's REALIZED
    velocities, the high band (`_cortical_thinking`)."""
    grid = log_freq_grid() if grid is None else grid
    bh = _in_band(breath_hz, _BREATH_BAND)
    hh = _in_band(heart_hz, _HEART_BAND)
    breath = _gaussian_bump(grid, bh)
    heart = _gaussian_bump(grid, hh)
    if cortical_velocities is not None:
        think = _norm(_cortical_thinking(
            cortical_velocities,
            cortical_activation if cortical_activation is not None
            else np.ones(np.asarray(cortical_velocities).shape),
            grid, dt,
        ))
    else:
        think = np.zeros_like(grid)
    slow = _norm(slow_spectrum(chem_traj, grid))
    tones = _timewave_tones(grid)
    # The measured/expressed bands (breath/heart/thinking/mood) are peak-
    # normalized TOGETHER. The timewave tones are ANALYTIC markers (known periods
    # — a 40 s buffer can't FFT a 90-min wave), so they ride as a FIXED faint
    # floor via max-overlay, NOT summed into the normalized power. Summing them in
    # made the slow tones bounce up/down as the live bands rescaled the shared
    # peak each refresh — the «90-мин колеблется» artifact. Decoupled now: the
    # markers sit still, the trace shows only what's genuinely measured.
    measured = _norm(breath + heart + 0.8 * think + 0.6 * slow)
    power = np.maximum(measured, _TONE_DISPLAY_FLOOR * tones)
    return {
        "power": [round(float(v), 4) for v in power],
        "peaks": {
            "breath": bh,
            "heart": hh,
            "thinking": _peak_in_band(grid, think, *_THINK_BAND),
            "mood": _peak_in_band(grid, slow, *_SLOW_BAND),
            "infradian": _TIMEWAVES_HZ["infradian"],
            "circadian": _TIMEWAVES_HZ["circadian"],
            "ultradian": _TIMEWAVES_HZ["ultradian"],
        },
        "has_signal": True,
    }


def _peak_align(f_a: float | None, f_b: float | None, tol_octaves: float = 0.3) -> float:
    """How aligned two peaks are ∈ [0,1] — Gaussian on their octave distance
    (log-symmetric, like the balance corridor). 1 = same frequency."""
    if not f_a or not f_b:
        return 0.0
    d = abs(math.log2(f_b / f_a))
    return float(math.exp(-0.5 * (d / tol_octaves) ** 2))


def resonance(human_peaks: dict, baddle_peaks: dict) -> dict:
    """Human↔baddle resonance from peak alignment in the overlap (bio) band.
    breath weighted higher — it's the voluntary entrainment channel («дышать
    вместе»). Reports the per-channel alignment + which side runs faster, so the
    analyzer's marked maxima explain the number."""
    hb, bb = human_peaks.get("breath"), baddle_peaks.get("breath")
    hh, bh = human_peaks.get("heart"), baddle_peaks.get("heart")
    r_breath = _peak_align(hb, bb)
    r_heart = _peak_align(hh, bh)
    have = [r for r, ok in ((r_breath, hb and bb), (r_heart, hh and bh)) if ok]
    if r_breath and (hb and bb) and r_heart and (hh and bh):
        value = 0.6 * r_breath + 0.4 * r_heart
    elif have:
        value = sum(have) / len(have)
    else:
        value = 0.0
    band = (
        "резонанс" if value > 0.66
        else "частично" if value > 0.33
        else "расхождение" if have else "нет сигнала"
    )
    lead = None
    if hb and bb and abs(math.log2(bb / hb)) > 0.1:
        lead = "baddle" if bb > hb else "человек"
    return {
        "value": round(float(value), 3),
        "band": band,
        "breath": round(float(r_breath), 3),
        "heart": round(float(r_heart), 3),
        "lead": lead,
    }
