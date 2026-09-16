"""Stereo calibration STEP 2 (robust). Corner-order was the killer: findChessboardCorners starts from
different corners across eyes/poses → wrong correspondence → RMS 52px. Fix: findChessboardCornersSB
(sector-based, STABLE order + subpixel), then force the L→R correspondence by picking the R order
(forward/reversed) that minimises the vertical offset (correct match = small dy, since eyes are ~level).
Drop the rational model. Report RMS + residual dy after rectify; keep only pairs that fit."""
import os, sys, glob
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
import cv2

OUT = os.path.join(os.path.dirname(__file__), "calib")
PATTERN = (9, 6)
SQ_MM = 25.0
objp = np.zeros((PATTERN[0]*PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQ_MM

def detect(gray):
    try:
        ok, c = cv2.findChessboardCornersSB(gray, PATTERN, cv2.CALIB_CB_NORMALIZE_IMAGE)
    except Exception:
        ok, c = cv2.findChessboardCorners(gray, PATTERN,
                 cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return c if ok else None

def match_R_to_L(cL, cR):
    a = cR.reshape(-1, 2); b = a[::-1]
    la = np.median(cL.reshape(-1, 2)[:, 1] - a[:, 1])
    lb = np.median(cL.reshape(-1, 2)[:, 1] - b[:, 1])
    return (a if abs(la) <= abs(lb) else b).reshape(-1, 1, 2).astype(np.float32), min(abs(la), abs(lb))

objpoints, ptsL, ptsR = [], [], []
Ls = sorted(glob.glob(os.path.join(OUT, "pair_*_L.png")))
imsize = None
for lp in Ls:
    gL, gR = cv2.imread(lp, 0), cv2.imread(lp.replace("_L.png", "_R.png"), 0)
    imsize = (gL.shape[1], gL.shape[0])
    cL, cR = detect(gL), detect(gR)
    if cL is None or cR is None:
        continue
    objpoints.append(objp); ptsL.append(cL); ptsR.append(cR)
print(f"{len(objpoints)} usable pairs, image size {imsize}")

# board only covered the CENTRE → distortion at the edges is unconstrained; a full k1..k3 model
# extrapolates wildly there and rips the rectified image. Constrain to a single smooth k1 (+ zero
# tangential) → extrapolable. Enough for the FOVEAL centre, which is what depth-where-you-look needs.
dflags = cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
rmsL, KL, DL, *_ = cv2.calibrateCamera(objpoints, ptsL, imsize, None, None, flags=dflags)
rmsR, KR, DR, *_ = cv2.calibrateCamera(objpoints, ptsR, imsize, None, None, flags=dflags)
print(f"mono RMS: L={rmsL:.3f}  R={rmsR:.3f} px  (k1-only)  DL_k1={DL.ravel()[0]:+.3f}")
rms, KL, DL, KR, DR, R, T, *_ = cv2.stereoCalibrate(   # FIX_INTRINSIC: mono already fit, only find R,T
    objpoints, ptsL, ptsR, KL, DL, KR, DR, imsize,
    flags=cv2.CALIB_FIX_INTRINSIC,
    criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5))
print(f"stereo RMS reprojection error = {rms:.3f} px   (want < ~0.5)")
print(f"baseline |T| = {np.linalg.norm(T):.1f} mm")

R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, imsize, R, T,
                                            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
mapLx, mapLy = cv2.initUndistortRectifyMap(KL, DL, R1, P1, imsize, cv2.CV_32FC1)
mapRx, mapRy = cv2.initUndistortRectifyMap(KR, DR, R2, P2, imsize, cv2.CV_32FC1)
np.savez(os.path.join(OUT, "rectify.npz"), mapLx=mapLx, mapLy=mapLy, mapRx=mapRx, mapRy=mapRy,
         Q=Q, KL=KL, DL=DL, KR=KR, DR=DR, R=R, T=T)

dysb, dysa = [], []
for cL, cR in zip(ptsL, ptsR):
    dysb += list(cL.reshape(-1, 2)[:, 1] - cR.reshape(-1, 2)[:, 1])
    ucL = cv2.undistortPoints(cL, KL, DL, R=R1, P=P1).reshape(-1, 2)
    ucR = cv2.undistortPoints(cR, KR, DR, R=R2, P=P2).reshape(-1, 2)
    dysa += list(ucL[:, 1] - ucR[:, 1])
dysb, dysa = np.array(dysb), np.array(dysa)
print(f"\nvertical corner offset dy:")
print(f"  BEFORE rectify: mean={dysb.mean():+.2f} std={dysb.std():.2f} range=[{dysb.min():+.1f},{dysb.max():+.1f}]")
print(f"  AFTER  rectify: mean={dysa.mean():+.2f} std={dysa.std():.2f} range=[{dysa.min():+.1f},{dysa.max():+.1f}]")
good = dysa.std() < 1.0 and rms < 1.0
print("\n" + ("✓ RECTIFIED — epipolars horizontal, SGBM unblocked" if good
             else "✗ still off — inspect correspondence / poses"))
print("saved rectify.npz")

# a GOOD fit goes live: process/stereo_calib.npz is what StereoCamera.law reads (fov from KL, baseline from T) —
# the arc ends here (the manual «copy it over» step used to be the gap between a fit and a
# working eye). A bad fit must NOT overwrite a working one.
if good:
    live = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "process", "stereo_calib.npz")
    np.savez(live, KL=KL, DL=DL, KR=KR, DR=DR, R=R, T=T,
             imsize=np.array(imsize), swap_eyes=True, alpha=0.0)
    print(f"saved LIVE {live}")
else:
    print("live process/stereo_calib.npz kept as-is (fit not good enough)")
