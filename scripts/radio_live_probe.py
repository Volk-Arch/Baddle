"""radio_live_probe — the NEW live-radio pieces (radio_probe.py already proved the ear eats a stream):

  DRIVER    — RadioFeed plays a source at REAL-TIME pace on a background thread, feeds the ear, the VAD
              segments events out of the flow, and it stops clean when the source ends.
  TUNE/STOP — rt.tune_radio starts a feed, rt.stop_radio silences it (hands the ear back).
  DORMANT   — no station configured → the autonomous «хочу послушать» self-goal does NOT fire (opt-in).
  SELF-GOAL — bored (curiosity) + alone + a station set → the substrate tunes in ITSELF: a 'radio' goal
              plus a live feed, exactly the shape of the autonomous ride.
  RESOLVE   — when the session ends, the resolver closes the radio goal.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/radio_live_probe.py
"""
import os
import sys
import time

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")   # no LLM — this is the EAR, not S2
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.radio import RadioFeed, COCHLEAR_SR  # noqa: E402
import process.self_goals as sg  # noqa: E402

SR = COCHLEAR_SR


def _tune(freqs, dur):
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.3).astype(np.float32)


def _write_wav(path, samples, sr=SR):
    """A mono 16-bit WAV a `radio_station` path can point at (exercises load_audio too)."""
    import wave
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _audio_eps(rt):
    return [s for s in rt.substrate.phase_memory._snapshots
            if (getattr(s, "context", {}) or {}).get("source") == "audio"]


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    rt.tick(2)
    dr = getattr(rt, "_drive_run", None)        # stop the autonomous ride a fresh runtime starts
    if dr is not None:
        try:
            dr.stop()
        except Exception:
            pass
        rt._drive_run = None
    ok = True

    # 1. DRIVER — real-time paced, feeds the ear, VAD segments, stops clean
    sil = np.zeros(int(0.5 * SR), np.float32)
    tune = _tune([220.0, 277.18, 329.63], 1.2)
    speech = (np.random.default_rng(1).standard_normal(int(1.2 * SR)).astype(np.float32)) * 0.3
    stream = np.concatenate([sil, tune, sil, speech, sil])
    feed = RadioFeed(rt, stream, loop=False)
    t0 = time.perf_counter()
    feed.start()
    for _ in range(240):
        if not feed.running:
            break
        time.sleep(0.05)
    elapsed = time.perf_counter() - t0
    dur = len(stream) / SR
    paced = dur * 0.6 < elapsed < dur * 2.0 + 1.0       # real-time-ish, not as-fast-as-possible
    eps = len(_audio_eps(rt))
    driver = feed.chunks_fed > 0 and eps >= 1 and paced and not feed.running
    print(f"DRIVER   : chunks {feed.chunks_fed}, events {eps}, {elapsed:.1f}s vs {dur:.1f}s audio (paced {paced})  → {driver}")
    ok &= driver

    # 2. TUNE / STOP
    f2 = rt.tune_radio(tune, loop=True)                 # non-str source → treated as a waveform
    time.sleep(0.1)
    on = f2 is not None and f2.running and rt._radio_feed is f2
    rt.stop_radio()
    time.sleep(0.1)
    off = (not f2.running) and rt._radio_feed is None
    print(f"TUNE/STOP: started {on}, stopped {off}  → {on and off}")
    ok &= on and off

    # ── force «bored + alone» for the autonomy tests ──
    sg.character_weights = lambda _rt: {"growth": 1.0, "self_preservation": 0.0}
    sg._drive_pressures = lambda _rt: {"curiosity": 1.0, "spare": 0.0, "valence_debt": 0.0,
                                       "energy_low": 0.0, "balance_off": 0.0, "neglect": 0.0}
    sg._recent_scout_topic = lambda _rt: None           # no topic → no arc, radio isn't tie-blocked
    rt.mark_user_away()
    rt._last_stream_wall = 0.0                           # senses have been quiet (the auto-ride's video
    #                                                     feed set this recently; force the idle state)

    # 3. DORMANT — no station → the self-goal must NOT tune in
    rt._last_self_goal_ts = 0.0
    rt.radio_station = None
    sg.maybe_set_own_goal(rt)
    dormant = getattr(rt, "_radio_feed", None) is None
    print(f"DORMANT  : no station → radio feed {getattr(rt, '_radio_feed', None)}  → {dormant}")
    ok &= dormant

    # 4. SELF-GOAL — a station set → the substrate tunes in on its own (a real WAV path, like the app)
    import tempfile
    station_path = _write_wav(os.path.join(tempfile.gettempdir(), "baddle_station.wav"),
                              np.tile(tune, 3))
    rt._last_self_goal_ts = 0.0
    rt.radio_station = station_path
    gid = sg.maybe_set_own_goal(rt)
    node = rt.graph.get_node(gid) if gid else None
    kind = node.extras.get("self_goal_kind") if node else None
    running = getattr(rt, "_radio_feed", None) is not None and rt._radio_feed.running
    selfgoal = kind == "radio" and running
    print(f"SELF-GOAL: kind={kind}, feed running {running}  → {selfgoal}")
    ok &= selfgoal

    # 5. RESOLVE — session ends (feed stopped) → the resolver closes the goal
    rt.stop_radio()
    resolved = sg.maybe_resolve_own_goals(rt)
    resolve_ok = bool(gid) and gid in resolved
    print(f"RESOLVE  : radio goal closed on session end  → {resolve_ok}")
    ok &= resolve_ok

    print("=" * 56)
    print(f"RADIO LIVE + AUTONOMY: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
