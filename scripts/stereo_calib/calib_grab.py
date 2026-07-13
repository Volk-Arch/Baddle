"""Stereo calibration — STEP 1: collect chessboard pairs. Each run grabs ONE frame, detects the 9x6
inner corners in BOTH eyes, and if both succeed saves the pair to calib/. Move the board between runs
(different angles, tilts, distances, and different regions of the frame — corners, centre, near, far).
Aim for ~18-20 good pairs. Prints how many collected + a quick hint if a detection failed.

Run repeatedly:  .venv/Scripts/python.exe calib_grab.py
Reset:           .venv/Scripts/python.exe calib_grab.py reset"""
import os, sys, glob
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
import cv2
from process.stereo_camera import StereoCamera

OUT = os.path.join(os.path.dirname(__file__), "calib")
os.makedirs(OUT, exist_ok=True)
PATTERN = (9, 6)                                  # inner corners (our printed board)

if len(sys.argv) > 1 and sys.argv[1] == "reset":
    for f in glob.glob(os.path.join(OUT, "*")):
        os.remove(f)
    print("calib/ cleared."); sys.exit(0)

cam = StereoCamera()
fr = None
for _ in range(12):
    ok, f = cam.cap.read()
    if ok and f is not None:
        fr = f
cam.release()
if fr is None:
    print("NO FRAME"); sys.exit(1)

w = fr.shape[1] // 2
leftB, rightB = fr[:, w:], fr[:, :w]              # RIGHT|LEFT → left eye = right half
gL = cv2.cvtColor(leftB, cv2.COLOR_BGR2GRAY)
gR = cv2.cvtColor(rightB, cv2.COLOR_BGR2GRAY)

flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
okL, cL = cv2.findChessboardCorners(gL, PATTERN, flags)
okR, cR = cv2.findChessboardCorners(gR, PATTERN, flags)

n = len(glob.glob(os.path.join(OUT, "pair_*_L.png")))
if okL and okR:
    idx = n
    cv2.imwrite(os.path.join(OUT, f"pair_{idx:02d}_L.png"), gL)
    cv2.imwrite(os.path.join(OUT, f"pair_{idx:02d}_R.png"), gR)
    # a preview with drawn corners so we can eyeball coverage
    prevL = cv2.drawChessboardCorners(cv2.cvtColor(gL, cv2.COLOR_GRAY2BGR), PATTERN, cL, okL)
    cv2.imwrite(os.path.join(OUT, f"pair_{idx:02d}_preview.png"), prevL)
    print(f"✓ SAVED pair {idx:02d}  — total {idx+1} good pairs. Move the board, run again.")
else:
    miss = ("left" if not okL else "") + (" & right" if not okR else "") if not (okL and okR) else ""
    print(f"✗ no detection ({'left' if not okL else 'right'} eye missed the board) — total {n} good pairs.")
    print("  tips: whole board visible in BOTH eyes, hold steady, avoid glare, fill more of the frame.")
