"""adapter_test.py — verify multi-modal adapters protocol.

Все adapters output phases в [0, 2π], shape (n_channels,), distinct
inputs дают distinct outputs.
"""
from __future__ import annotations

import sys
import numpy as np

from adapter import (
    PhaseTextAdapter, StreamingPhaseAdapter,
    HRVPhaseAdapter, AudioPhaseAdapter,
)


def test_hrv_adapter():
    print("\n=== HRVPhaseAdapter ===")
    a = HRVPhaseAdapter(n_channels=3)
    results = []

    # None → zeros
    p_none = a.encode(None)
    results.append(('None → zeros', np.allclose(p_none, 0)))

    # Scalar в bounds
    p = a.encode(0.5)
    results.append(('shape (3,)', p.shape == (3,)))
    results.append(('phases в [0, 2π)', np.all(p >= 0) and np.all(p < 2 * np.pi)))

    # Different scalars → different phases
    p1 = a.encode(0.2)
    p2 = a.encode(0.8)
    results.append(('different inputs differentiate',
                    not np.allclose(p1, p2)))

    # Out-of-bounds clipping
    p_high = a.encode(2.0)  # clipped к 1.0
    p_one = a.encode(1.0)
    results.append(('clipping >1.0', np.allclose(p_high, p_one)))

    # RR interval input
    rr = np.array([800.0, 820.0, 790.0, 810.0, 805.0])  # typical healthy ms
    p_rr = a.encode_rr_intervals(rr)
    results.append(('RR intervals → valid phases',
                    p_rr.shape == (3,) and np.all(p_rr >= 0)))

    # Empty RR
    p_empty = a.encode_rr_intervals(np.array([]))
    results.append(('empty RR → zeros', np.allclose(p_empty, 0)))

    for name, passed in results:
        mark = '✅' if passed else '❌'
        print(f"  {mark} {name}")
    return all(p for _, p in results)


def test_audio_adapter():
    print("\n=== AudioPhaseAdapter ===")
    a = AudioPhaseAdapter(n_channels=4)
    results = []

    # None → zeros
    p_none = a.encode(None)
    results.append(('None → zeros', np.allclose(p_none, 0)))

    # Empty array → zeros
    p_empty = a.encode(np.array([]))
    results.append(('empty → zeros', np.allclose(p_empty, 0)))

    # Random audio в bounds
    np.random.seed(42)
    audio = np.random.randn(1000)
    p = a.encode(audio)
    results.append(('shape (4,)', p.shape == (4,)))
    results.append(('phases в [0, 2π)', np.all(p >= 0) and np.all(p < 2 * np.pi)))

    # Different audio signals → different phases
    sine = np.sin(np.linspace(0, 100, 1000))
    noise = np.random.randn(1000)
    p_sine = a.encode(sine)
    p_noise = a.encode(noise)
    results.append(('sine vs noise differentiate',
                    not np.allclose(p_sine, p_noise)))

    # Higher channel count works
    a_big = AudioPhaseAdapter(n_channels=6)
    p_big = a_big.encode(audio)
    results.append(('n_channels=6 supported',
                    p_big.shape == (6,) and np.all(p_big >= 0)))

    for name, passed in results:
        mark = '✅' if passed else '❌'
        print(f"  {mark} {name}")
    return all(p for _, p in results)


def test_text_adapter_quick():
    print("\n=== PhaseTextAdapter (quick check) ===")
    a = PhaseTextAdapter(n_channels=8)
    results = []

    p_empty = a.encode("")
    results.append(('empty string → zeros', np.allclose(p_empty, 0)))

    p1 = a.encode("calm")
    p2 = a.encode("stressed")
    results.append(('shape (8,)', p1.shape == (8,)))
    results.append(('phases в [0, 2π)', np.all(p1 >= 0) and np.all(p1 < 2 * np.pi)))
    results.append(('different texts differentiate', not np.allclose(p1, p2)))
    results.append(('deterministic',
                    np.allclose(a.encode("calm"), p1)))

    for name, passed in results:
        mark = '✅' if passed else '❌'
        print(f"  {mark} {name}")
    return all(p for _, p in results)


def test_protocol_consistency():
    """Все adapters return phases в [0, 2π], shape (n_channels,)."""
    print("\n=== Adapter protocol consistency ===")
    results = []

    adapters_signals = [
        ('PhaseText', PhaseTextAdapter(n_channels=8), "test"),
        ('HRV scalar', HRVPhaseAdapter(n_channels=3), 0.5),
        ('Audio', AudioPhaseAdapter(n_channels=4), np.random.randn(1000)),
    ]

    for name, adapter, signal in adapters_signals:
        p = adapter.encode(signal)
        ok = (
            isinstance(p, np.ndarray)
            and p.shape == (adapter.n_channels,)
            and p.dtype == np.float64
            and np.all(p >= 0) and np.all(p <= 2 * np.pi)
        )
        results.append((f'{name} protocol compliant', ok))

    for name, passed in results:
        mark = '✅' if passed else '❌'
        print(f"  {mark} {name}")
    return all(p for _, p in results)


def main():
    print("Multi-modal adapter tests")
    a = test_hrv_adapter()
    b = test_audio_adapter()
    c = test_text_adapter_quick()
    d = test_protocol_consistency()
    print(f"\n=== Summary ===")
    for name, passed in [('HRV', a), ('Audio', b), ('Text', c), ('Protocol', d)]:
        print(f"  {'✅' if passed else '❌'} {name}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
