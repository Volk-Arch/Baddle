"""Verify the engine-sound feedback loop is BIOLOGICALLY QUIET (Igor 2026-07-12: build it, but
the motor must enter hearing faintly, not distract, not escalate into deliberate thought).

Checks, against a silent baseline:
  HEARD      — distinct speeds write DISTINCT phonemic phases (speed is recoverable → bindable),
               and the map is ordered (faster = a steady direction, from the probe's formant sweep).
  FAINT      — the slot's gain is the low ambient _ENGINE_GAIN, not full drive.
  STEADY     — a constant speed does NOT drift the cortical coherence away from baseline (no
               spike that would steal focus / spike prediction error).
  NO JOLT    — NE/ACh chem stay flat (feed_audio's prosodic-arousal path is NOT taken).
  NO PRESENCE— _last_audio_ts untouched, _user_present() stays False (the engine is not a user;
               a false presence would wake the cortical-tone coupling → drift toward thinking).
  MASKED     — with a real audio event recent, the hum YIELDS: gain restored to 1.0, a voice's
               phases left intact.
  RELEASED   — release_self_motion() hands the slot back at full gain.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/engine_sound_probe.py
"""
import os
import sys

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from api.runtime_sensors import _ENGINE_GAIN  # noqa: E402


def circ(a, b):
    return float(np.mean(np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)))


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    rt.tick(3)
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
    cr = rt.substrate.cortical_resonator
    ok = True

    # ── baseline (no engine) — SETTLE well first (the fresh field's coherence/chem drift for
    # ~tens of ticks), then record the idle field + chem ──
    for _ in range(100):
        rt.tick(1)
    base_ne = float(rt.loop.state.chem[2]); base_ach = float(rt.loop.state.chem[3])

    # ── HEARD + ordered: sweep speed, collect phonemic phases per speed ──
    speeds = np.linspace(0.05, 1.0, 10)
    phases = []
    for s in speeds:
        rt.hear_self_motion(float(s))
        phases.append(rt._cortical_channels[ps:pe].copy())
        rt.tick(1)
    phases = np.array(phases)
    d_from_idle = np.array([circ(phases[0], phases[i]) for i in range(len(speeds))])
    # nearest-neighbour separation across the 10 speeds
    N = len(speeds)
    D = np.array([[circ(phases[i], phases[j]) for j in range(N)] for i in range(N)]) + np.eye(N) * 9
    nn = D.min(axis=1)
    rx = np.argsort(np.argsort(speeds)).astype(float); ry = np.argsort(np.argsort(d_from_idle)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    spear = float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))
    heard = nn.min() > 0.02 and d_from_idle.max() > 0.2
    ordered = spear > 0.6
    print(f"HEARD       : nn_min {nn.min():.3f} span {d_from_idle.max():.3f} rad  → {heard}")
    print(f"ORDERED     : Spearman(speed, dist-from-idle) {spear:+.2f}  → {ordered}")
    ok &= heard and ordered

    # ── FAINT: the slot's gain is the low ambient level ──
    g = rt._cortical_gain[ps:pe]
    faint = np.allclose(g, _ENGINE_GAIN, atol=1e-6)
    print(f"FAINT       : phonemic gain {g.mean():.3f} (== {_ENGINE_GAIN}?)  → {faint}")
    ok &= faint

    # ── STEADY: a constant-speed hum must not push the cortical field outside its OWN idle
    # fluctuation band — the distraction that steals focus / wakes deliberate thought is an
    # ignition OUTLIER (the DMN's spontaneous recall fires on a z>2σ coherence spike), not a
    # modest steady offset. Cortical coherence is intrinsically bursty, so measure long windows
    # and BRACKET the hum between two idle windows to subtract the field's own slow drift.
    def window(n, speed=None):
        out = []
        for _ in range(n):
            if speed is not None:
                rt.hear_self_motion(speed)
            rt.tick(1)
            out.append(float(cr.coherence()))
        return np.array(out)

    idle_a = window(50)
    for _ in range(15):
        rt.hear_self_motion(0.5); rt.tick(1)                    # let the hum reach steady state
    hum = window(50, speed=0.5)
    rt.release_self_motion()
    idle_b = window(50)
    idle_mean = 0.5 * (idle_a.mean() + idle_b.mean())           # brackets subtract slow drift
    idle_std = float(np.std(np.concatenate([idle_a, idle_b])))
    # (a) the hum's operating point stays within the field's own idle band (no runaway),
    # (b) the hum adds no oscillation (std not inflated), (c) no z>2σ ignition-outlier RATE
    # above idle's own — the actual «would it wake recall» test.
    thr = idle_mean + 2 * idle_std
    hum_outlier = float(np.mean(hum > thr)); idle_outlier = float(np.mean(np.concatenate([idle_a, idle_b]) > thr))
    steady = (abs(hum.mean() - idle_mean) < 2 * idle_std
              and np.std(hum) < 2 * idle_std
              and hum_outlier <= idle_outlier + 0.05)
    print(f"STEADY      : coh idle {idle_mean:.3f}±{idle_std:.3f} → hum {hum.mean():.3f}±{np.std(hum):.3f} "
          f"| z>2σ outliers idle {idle_outlier:.0%} hum {hum_outlier:.0%}  → {steady}")
    ok &= steady

    # ── NO JOLT: NE/ACh must not rise (feed_audio's arousal path NOT taken) ──
    ne, ach = float(rt.loop.state.chem[2]), float(rt.loop.state.chem[3])
    no_jolt = (ne - base_ne) < 0.05 and (ach - base_ach) < 0.05
    print(f"NO JOLT     : NE {base_ne:.3f}→{ne:.3f}  ACh {base_ach:.3f}→{ach:.3f}  → {no_jolt}")
    ok &= no_jolt

    # ── NO PRESENCE: the engine is my own body sound, not a user/other — the hear_self_motion
    # CALL itself must mark NEITHER presence timestamp (a false presence would wake the cortical-
    # tone coupling → drift toward deliberate thought). Measured tightly around the call alone —
    # tick()'s own DMN bookkeeping is not the engine's doing, so it must not be in the window.
    a0, u0 = float(rt._last_audio_ts), float(rt._last_user_activity_ts)
    for s in (0.2, 0.9):
        rt.hear_self_motion(float(s))
    no_presence = (float(rt._last_audio_ts) == a0 and float(rt._last_user_activity_ts) == u0)
    print(f"NO PRESENCE : hear_self_motion touched audio_ts {float(rt._last_audio_ts)!=a0} / "
          f"user_activity {float(rt._last_user_activity_ts)!=u0}  → {no_presence}")
    ok &= no_presence

    # ── MASKED: a real audio event recent → the hum yields, a voice survives ──
    rt.release_self_motion()
    voice_phases = (np.arange(pe - ps, dtype=float) * 0.3) % (2 * np.pi)
    rt._set_cortical_input_slot(ps, pe, phases=voice_phases)     # a voice just wrote the slot (gain ones)
    rt._last_audio_ts = float(rt.loop.ts)                        # …and it was recent
    rt.hear_self_motion(0.8)                                     # engine tries to hum
    masked = (circ(rt._cortical_channels[ps:pe], voice_phases) < 1e-6
              and np.allclose(rt._cortical_gain[ps:pe], 1.0))
    print(f"MASKED      : voice phases intact + gain restored to 1.0  → {masked}")
    ok &= masked

    # ── RELEASED: after a hum, release restores full gain ──
    rt._last_audio_ts = -1e9
    rt.hear_self_motion(0.5)                                     # hum on → gain low
    rt.release_self_motion()
    released = np.allclose(rt._cortical_gain[ps:pe], 1.0)
    print(f"RELEASED    : gain back to 1.0 after release  → {released}")
    ok &= released

    print("=" * 60)
    print(f"ENGINE SOUND — biologically quiet & bindable: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
