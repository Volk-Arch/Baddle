"""StereoCamera — physical side-by-side stereo capture for the substrate's depth path.

A wide side-by-side USB stereo camera puts BOTH eyes in one frame; this splits them into
(left_eye, right_eye) so the caller does `feed_video_frame(left_eye, frame_right=right_eye)`
→ `_earned_disparity` → `_last_nearness`. NO new substrate code — the depth chain (process/video
`_earned_disparity`) is already wired; this only feeds it a real pair.

⚠ THIS camera is **RIGHT|LEFT** — the physical LEFT eye is the RIGHT half of the frame. The
the disparity sign convention needs that split; a probe pinned it (keyboard reads near, wall far
ONLY this way; the naïve L|R split read the blank wall as «near»). `right_left=True` bakes it in.

⭐ КАМЕРА НЕ ПРОРЕЖИВАЕТ. Плотность выбирает КЛЕТКА своим масштабом — это её работа, а не
источника (`docs/eye.md` §1: «больше клеток берётся ПЛОТНЕЕ КАМЕРОЙ, а не правкой числа»). Здесь
стоя́ло `RETINA_W, RETINA_H = 256, 144` — числа ПРЕЖНЕГО органа, доставшиеся от эпохи назначенной
сетчатки, — и они делали пиксель источника ВТРОЕ грубее объявленного глазу (0.2555° против
0.0879°): фовея в 0.30° укладывалась в ОДИН отсчёт, и читать её было нечем. Мерено на живом кадре:
колец с НЕЗАВИСИМЫМ измерением 10 из 22 против 16, средний вес независимости 0.652 против 0.870.

Capture is opencv-python-headless (requirements.txt) via DirectShow, and the pair is asked for in
MJPEG — per-frame JPEG keeps hi-freq far better than an H.264 stream, and uncompressed YUY2 at
2560×720 costs 3.7 MB a frame. The sim provides synthetic stereo without any of this.
"""
from __future__ import annotations

import numpy as np
from utils.swallow import swallowed


def _fourcc_name(v) -> str:
    """Чем камера СТАЛА, а не что у неё просили: код формата обратно в четыре буквы."""
    b = [(int(v) >> (8 * i)) & 0xFF for i in range(4)]
    return "".join(chr(c) if 32 <= c < 127 else "?" for c in b)


class StereoCamera:
    """Open a side-by-side stereo webcam; `read()` → (left_eye, right_eye) RGB, НАТИВНЫЕ."""

    def __init__(self, index: "int | None" = None, width: int = 2560, height: int = 720,
                 right_left: bool = True):
        import cv2
        self._cv2 = cv2
        self.right_left = bool(right_left)
        self.fourcc = "?"            # чем камера СТАЛА — заполняет `_open`, спросив у НЕЁ
        self.cap = self._open(index, int(width), int(height))
        self._rect = self._load_rectify()   # rectify maps from process/stereo_calib.npz, or None

    def _load_rectify(self):
        """Build undistort+rectify maps from the saved calibration, or None if uncalibrated. Calibration
        (process/stereo_calib.npz: KL,DL,KR,DR,R,T from a chessboard run — see scripts/stereo_calib/)
        is what turns the raw pair's ±8px vertical epipolar drift into horizontal lines so block-matching
        works (probe 07-07: dense depth 13%→41% on the desk, the reach «щель» becomes legible). k1-only
        distortion + alpha=0 keep the FOVEAL centre clean (the board covered the centre = where the eye
        looks). Re-run scripts/stereo_calib if the camera or focus changes."""
        import os
        p = os.path.join(os.path.dirname(__file__), "stereo_calib.npz")
        if not os.path.exists(p):
            return None
        try:
            cv2 = self._cv2
            c = np.load(p)
            KL, DL, KR, DR, R, T = c["KL"], c["DL"], c["KR"], c["DR"], c["R"], c["T"]
            imsize = tuple(int(x) for x in c["imsize"])
            R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, imsize, R, T,
                                                        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
            mLx, mLy = cv2.initUndistortRectifyMap(KL, DL, R1, P1, imsize, cv2.CV_32FC1)
            mRx, mRy = cv2.initUndistortRectifyMap(KR, DR, R2, P2, imsize, cv2.CV_32FC1)
            # ⊙⊙⊙ ГЕОМЕТРИЯ ОБЪЯВЛЯЕТСЯ ИЗ СОБСТВЕННОЙ КАЛИБРОВКИ, а не задаётся числом. В `T` лежит
            # вектор между камерами — та самая БАЗА, измеренная по шахматной доске (`calib_run`
            # печатает её в мм), а в `KL` фокус в пикселях, откуда выводится УГОЛ ПОЛЯ:
            # `fov = 2·atan(W/(2·fx))`. Обе входят в дальность из плоскости пола и в предел стерео
            # `f·b`, и обе у физической пары СВОИ — задавать их умолчанием значило бы врать про
            # железо. ⚠ Угол берётся от ПОЛНОГО сенсора: он свойство оптики и от уменьшения кадра
            # не меняется. Высоту глаза калибровка не знает — она про установку, не про камеру.
            # ⊗ Калибровка объявляла угол и разнос через `set_optics` — снято 08-27: читателей
            # у объявления не было. Живой контракт источника едет в `depth_law` рядом с кадром.
            return {"mLx": mLx, "mLy": mLy, "mRx": mRx, "mRy": mRy, "Q": Q,
                    "swap": bool(c["swap_eyes"]) if "swap_eyes" in c else True}
        except Exception:
            return None

    def _open(self, index, width, height):
        cv2 = self._cv2
        for idx in ([index] if index is not None else [0, 1, 2]):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)      # DirectShow — the Windows capture backend
            if not cap.isOpened():
                continue
            # ⚠⚠ ПОРЯДОК ЗДЕСЬ ЕСТЬ ЧАСТЬ ЗАПРОСА, А НЕ ВКУС. Формат просится ПОСЛЕ размера:
            # спрошенный ПЕРВЫМ, он молча не берётся — камера остаётся в несжатом YUY2, 3.7 МБ на
            # кадр. Мерено на этой камере: 336.0 мс против 33.6 (2.98 Гц против 29.7), ВДЕСЯТЕРО.
            # ⊗⊗ И `cap.set` возвращает True В ОБОИХ СЛУЧАЯХ — то есть признак успеха здесь ЛЖЁТ,
            # и читать его бесполезно. Единственная честная проверка — спросить у камеры, чем она
            # СТАЛА, а не чем её просили быть. Геометрия при смене формата не меняется (мерено
            # фазовой корреляцией: сдвиг < 0.07 px в каждой половине порознь) ⇒ калибровка в силе.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for _ in range(6):
                cap.read()                                 # warm up — a cold first frame is dark
            ok, fr = cap.read()
            if ok and fr is not None and fr.shape[1] >= 2 * fr.shape[0]:   # wide 2:1 = side-by-side pair
                self.fourcc = _fourcc_name(cap.get(cv2.CAP_PROP_FOURCC))
                return cap
            cap.release()
        raise RuntimeError("no side-by-side stereo camera found (a wide 2:1 device on index 0-2)")

    def read(self):
        """→ (left_eye, right_eye) RGB uint8 В РОДНОМ РАЗМЕРЕ, or (None, None) on a dropped frame.
        Feed as `runtime.feed_video_frame(left_eye, frame_right=right_eye)`. Mono/nearness path —
        unchanged; dense-depth callers use `read_rectified()`."""
        ok, fr = self.cap.read()
        if not ok or fr is None:
            return None, None
        w = fr.shape[1] // 2
        a, b = fr[:, :w], fr[:, w:]                         # left half, right half of the frame
        left, right = (b, a) if self.right_left else (a, b)  # RIGHT|LEFT camera → left EYE is the right half
        return (np.ascontiguousarray(left[..., ::-1]),       # cv2 is BGR → RGB, и ничего больше
                np.ascontiguousarray(right[..., ::-1]))

    def read_rectified(self):
        """→ (left, right) NATIVE-res grayscale, undistorted + RECTIFIED (epipolars horizontal), in the
        order SGBM wants (positive disparity). None if uncalibrated or a dropped frame. This is the pair
        for dense depth: `cv2.StereoSGBM.compute(left, right) / 16` → disparity, reproject with `Q` →
        (x,y,z) voxels. probe 07-07: 41% dense on the desk, the reach gap reads far vs the near book."""
        if self._rect is None:
            return None, None
        ok, fr = self.cap.read()
        if not ok or fr is None:
            return None, None
        cv2 = self._cv2
        w = fr.shape[1] // 2
        a, b = fr[:, :w], fr[:, w:]
        left, right = (b, a) if self.right_left else (a, b)   # to physical eyes
        gL = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gR = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        rL = cv2.remap(gL, self._rect["mLx"], self._rect["mLy"], cv2.INTER_LINEAR)
        rR = cv2.remap(gR, self._rect["mRx"], self._rect["mRy"], cv2.INTER_LINEAR)
        return (rR, rL) if self._rect["swap"] else (rL, rR)   # swap → SGBM's positive-disparity convention

    @property
    def Q(self):
        """4×4 reprojection matrix (disparity → 3-D) from calibration, or None. `cv2.reprojectImageTo3D`."""
        return None if self._rect is None else self._rect["Q"]

    def release(self):
        try:
            self.cap.release()
        except Exception:
            swallowed()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _demo(n: int = 20):
    """Live: feed the physical camera to a fresh substrate, print what the trace ACTUALLY holds.
    ⊗ Здесь печатались `nearness` и `n_objects` — ключей с такими именами у тика НЕТ (проверено
    прогоном: толстый след есть `scene · focus · thin · fixations · spatial · paired`). Мёртвое
    чтение под `.get`, то есть молчащее: печатался None, а не ошибка.
    Run: .venv/Scripts/python.exe -m process.stereo_camera"""
    import os
    import time
    os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    with StereoCamera() as cam:
        print(f"камера: формат {cam.fourcc}")
        for i in range(n):
            left, right = cam.read()
            if left is None:
                break
            t = time.time()
            tr = rt.feed_video_frame(left, frame_right=right)
            print(f"frame {i:>2}: {left.shape[1]}×{left.shape[0]}  "
                  f"{'тонкий' if tr.get('thin') else 'ТОЛСТЫЙ'}  paired={tr.get('paired')}  "
                  f"{(time.time() - t) * 1000:.0f}ms")


if __name__ == "__main__":
    _demo()
