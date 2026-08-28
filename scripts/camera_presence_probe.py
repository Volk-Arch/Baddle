"""Verify camera presence — the third presence channel (beside chat + typing), earned HONESTLY.

Before: every vision frame marked the user active (feed_image → _mark_user_activity, unconditional),
so a saccade scan, a driven car POV, and an empty-room webcam all read as «the user is here». That
raw mark is now gated on `appraise` (a scan-fixation is the eye moving, not a fresh event), and real
camera presence is earned from a PERSON — a close moving body — in _sense_camera_presence.

Checks:
  EMPTY-ROOM  — a webcam stream of an empty room does NOT mark the user present (the core fix).
  PERSON      — a close moving body DOES: marks present + arms the greet if they'd been missed.
  DISTANT     — a small far motion (<4% of frame) does not (closeness = motion fraction).
  DRIVING     — a driven POV (declares depth_law) does not mark the user present (it's not the user).
  SINGLE-SHOT — a user-pushed image (/api/sensor/image, appraise=True) STILL marks activity (unchanged).
  LEAVES      — sustained stillness after presence drops the flag (hysteresis; a still moment ≠ «gone»).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/camera_presence_probe.py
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
from process.self_goals import understimulation_level  # noqa: E402
from process.stream import Stream as VideoStream   # ⊙ тик собран в один файл 08-28

H, W = 72, 128
BASE = np.tile(np.linspace(0.0, 255.0, W), (H, 1))     # fixed gradient background (real dynamic range)


def with_blob(frac):
    """BASE with a bright rectangle covering ~frac of the frame (a body entering the view)."""
    f = BASE.copy()
    r = int(H * frac ** 0.5); c = int(W * frac ** 0.5)
    f[:r, :c] = 255.0                                   # left columns are dark → a big, counted change
    return f


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    rt.tick(2)
    dr = getattr(rt, "_drive_run", None)                # stop the substrate's own autonomous ride so it
    if dr is not None:                                  # can't feed rt._video_stream during the probe
        try:
            dr.stop()
        except Exception:
            pass
        rt._drive_run = None
    rt._video_stream = None
    ok = True

    def away():
        rt.mark_user_away(); rt._user_arrival_pending = False
        rt._video_stream = None                          # fresh stream each scenario

    # 1. EMPTY-ROOM — a webcam of an empty room must NOT mark the user present (THE FIX)
    away()
    for _ in range(4):
        rt.feed_video_frame(BASE, skip_recall=True)      # static empty room, several frames
    empty = understimulation_level(rt) > 0.5 and not rt._user_present()
    print(f"EMPTY-ROOM   : still neglected {understimulation_level(rt):.2f}, present {rt._user_present()}  → {empty}")
    ok &= empty

    # 2. PERSON — a close moving body marks present AND arms the greet (they'd been missed)
    away()
    rt.feed_video_frame(BASE, skip_recall=True)          # prime prev (empty)
    rt.feed_video_frame(with_blob(0.15), skip_recall=True)   # a body enters
    person = rt._user_present() and bool(rt._user_arrival_pending)
    print(f"PERSON       : present {rt._user_present()}, greet armed {bool(rt._user_arrival_pending)}  → {person}")
    ok &= person

    # 3. DISTANT — a small far motion is not a close body
    away()
    rt.feed_video_frame(BASE, skip_recall=True)
    rt.feed_video_frame(with_blob(0.02), skip_recall=True)
    distant = not rt._user_present() and understimulation_level(rt) > 0.5
    print(f"DISTANT      : 2% motion → present {rt._user_present()}  → {distant}")
    ok &= distant

    # 4. DRIVING — a driven POV declares depth_law; even big motion must not mark the user present
    away()
    vs = VideoStream(rt)
    # ⊗ ЗДЕСЬ СТОЯЛ КОРТЕЖ `("recip", 1.0, 1.0)` — СТАРАЯ ФОРМА КОНТРАКТА. `depth_law` давно словарь
    # (`world.depth_law()`: `fov_deg` · `eye_h` · `baseline` · …), и `feed_frame` читает его через
    # `.get()` ⇒ проба роняла ОРГАНИЗМ своим же аргументом, не дойдя до собственного вопроса.
    # ⊙ Вопрос пробы — «объявлен ли depth_law», а не какой он; значения берутся у мира по имени.
    law = {"fov_deg": 90.0, "eye_h": 1.0, "baseline": 0.064}
    vs.feed_frame(BASE, depth_law=law)                   # prime prev
    vs.feed_frame(with_blob(0.20), depth_law=law)        # big motion, but it's the car POV
    driving = not rt._user_present() and not getattr(vs, "_cam_present", False)
    print(f"DRIVING      : depth_law set → present {rt._user_present()}, cam_present {getattr(vs,'_cam_present',False)}  → {driving}")
    ok &= driving

    # 5. SINGLE-SHOT — a user-pushed image still counts as activity (appraise=True, unchanged)
    away()
    rt.feed_image(with_blob(0.15))                       # /api/sensor/image path
    single = rt._user_present()
    print(f"SINGLE-SHOT  : pushed image marks present {single}  → {single}")
    ok &= single

    # 6. LEAVES — sustained stillness after presence drops it
    away()
    vs2 = VideoStream(rt)
    vs2._sense_camera_presence(BASE, with_blob(0.15))    # present
    was = vs2._cam_present
    blob = with_blob(0.15)
    for _ in range(_CAM_GONE_FRAMES + 2):
        vs2._sense_camera_presence(blob, blob)           # sits perfectly still (identical frames)
    leaves = was and not vs2._cam_present
    print(f"LEAVES       : still {_CAM_GONE_FRAMES}+ frames → present {vs2._cam_present}  → {leaves}")
    ok &= leaves

    print("=" * 60)
    print(f"CAMERA PRESENCE — person-gated, honest: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
