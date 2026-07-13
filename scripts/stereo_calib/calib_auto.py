"""Stereo calibration — STEP 1 AUTO: grab a frame every ~2.5s, detect the 9x6 corners in BOTH eyes,
save valid pairs, until TARGET good pairs or MAX_TRIES. Igor moves the board between grabs; the console
counter is the feedback. Keeps the camera open across grabs (flush the DirectShow buffer each time)."""
import os, sys, time, glob
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
sys.path.insert(0, r"C:\git\Baddle")
import cv2
from process.stereo_camera import StereoCamera

OUT = os.path.join(os.path.dirname(__file__), "calib")
os.makedirs(OUT, exist_ok=True)
PATTERN = (9, 6)
TARGET, MAX_TRIES, INTERVAL = 20, 70, 2.5
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK

cam = StereoCamera()
saved = len(glob.glob(os.path.join(OUT, "pair_*_L.png")))
print(f"start — {saved} pairs already collected; target {TARGET}", flush=True)

tries = 0
while saved < TARGET and tries < MAX_TRIES:
    tries += 1
    time.sleep(INTERVAL)
    fr = None
    for _ in range(6):                      # flush buffer → freshest frame
        ok, f = cam.cap.read()
        if ok and f is not None:
            fr = f
    if fr is None:
        print(f"[{tries:02d}] no frame — {saved}/{TARGET}", flush=True); continue
    w = fr.shape[1] // 2
    gL = cv2.cvtColor(fr[:, w:], cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(fr[:, :w], cv2.COLOR_BGR2GRAY)
    okL, cL = cv2.findChessboardCorners(gL, PATTERN, FLAGS)
    okR, cR = cv2.findChessboardCorners(gR, PATTERN, FLAGS)
    if okL and okR:
        i = saved
        cv2.imwrite(os.path.join(OUT, f"pair_{i:02d}_L.png"), gL)
        cv2.imwrite(os.path.join(OUT, f"pair_{i:02d}_R.png"), gR)
        cv2.imwrite(os.path.join(OUT, f"pair_{i:02d}_preview.png"),
                    cv2.drawChessboardCorners(cv2.cvtColor(gL, cv2.COLOR_GRAY2BGR), PATTERN, cL, okL))
        saved += 1
        print(f"[{tries:02d}] ✓ SAVED  —  {saved}/{TARGET} good pairs", flush=True)
    else:
        which = "left" if not okL else "right" if not okR else "?"
        print(f"[{tries:02d}] ✗ miss ({which} eye)  —  {saved}/{TARGET}", flush=True)

cam.release()
print(f"DONE — {saved} good pairs collected ({tries} tries)", flush=True)
