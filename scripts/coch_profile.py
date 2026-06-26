"""Блокер #2: ЧЕМ дорог coch-encode (`_cortical_text_adapter.encode`)? Вчера: 2-17с/предложение по ДЛИНЕ
(ingest_text_to_wave зовёт на каждое предложение ответа). Путь: text → espeak phonemize → формантный синтез
аудио → 24× cochlear convolve + hilbert. cProfile укажет доминанту → fix:
  · espeak/синтез доминирует → coch ленивый/фоновый (он вторичен для ответа — «context field for wave_walk»);
  · convolve/fft доминирует → fftconvolve (time-domain np.convolve → scipy.fftconvolve).

Run: python -u scripts/coch_profile.py
"""
from __future__ import annotations

import os
import sys
import time
import cProfile
import pstats
import io
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime


def main():
    rt = Runtime(auto_load=False)
    coch = rt._cortical_text_adapter
    print(f"# coch adapter: {type(coch).__name__}", flush=True)

    # реалистичное предложение ответа (~средняя длина replики baddle)
    SENT = ("Сольники собирают жемчужную соль на отмели в ночь большого отлива, "
            "потому что только тогда вода уходит достаточно далеко.")

    # warm up (espeak voice list, lazy init) — не мерим инициализацию
    coch.encode("разогрев")

    # A. абсолют — uncached (разный текст), median
    samples = []
    for k in range(5):
        t0 = time.perf_counter()
        coch.encode(SENT + f" вариация {k}")
        samples.append(time.perf_counter() - t0)
    print(f"# coch.encode на предложении ({len(SENT)} симв): median {statistics.median(samples) * 1000:.0f} ms\n", flush=True)

    # B. cProfile одного encode — где горит
    pr = cProfile.Profile()
    pr.enable()
    for k in range(3):
        coch.encode(SENT + f" профиль {k}")
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
    print("## tottime (где CPU):")
    print(s.getvalue())
    s2 = io.StringIO()
    pstats.Stats(pr, stream=s2).sort_stats("cumulative").print_stats(16)
    print("## cumulative:")
    print(s2.getvalue(), flush=True)

    # C. ВЕКТОРИЗАЦИЯ — батч fftconvolve + hilbert(axis=1) вместо 24× циклов. Та же математика?
    import numpy as np
    from scipy.signal import fftconvolve, hilbert as sp_hilbert
    from core.phoneme_synthesizer import text_to_audio

    cad = coch._cochlear   # CochlearPhaseAdapter (где _impulses / encode_complex / _filter_channels)

    def _time_call(fn):
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0

    def encode_complex_vec(cad, audio):
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        if len(x) == 0:
            return np.zeros(cad.n_channels, dtype=np.complex128)
        impulses = np.asarray(cad._impulses, dtype=np.float64)         # (24, ir_len) — равной длины
        channels = fftconvolve(np.broadcast_to(x, (cad.n_channels, len(x))),
                               impulses, mode="same", axes=1)          # (24, n) батч-свёртка
        analytic = sp_hilbert(channels, axis=1)                        # (24, n) батч-Hilbert
        env = np.abs(analytic)
        return np.sum(env * np.exp(1j * np.angle(analytic)), axis=1) / channels.shape[1]

    print("\n## C. векторизация — numerically идентично + быстрее?")
    audio = text_to_audio(SENT + " тест")
    cur = cad.encode_complex(audio)
    vec = encode_complex_vec(cad, audio)
    print(f"   max|diff| текущий vs вект: {float(np.max(np.abs(cur - vec))):.2e}")
    a = text_to_audio(SENT + " скорость")
    t_cur = statistics.median([_time_call(lambda: cad.encode_complex(a)) for _ in range(5)])
    t_vec = statistics.median([_time_call(lambda: encode_complex_vec(cad, a)) for _ in range(5)])
    print(f"   encode_complex текущий {t_cur * 1000:.0f} ms · вект {t_vec * 1000:.0f} ms · "
          f"ускорение {t_cur / max(t_vec, 1e-9):.1f}×")


if __name__ == "__main__":
    main()
