"""StereoCamera — a physical side-by-side stereo webcam, the third source of the eye's pair.

One frame holds both eyes, RIGHT|LEFT: the physical left eye is the right half, and the disparity sign needs that
split (`right_left=True`). `read()` returns the pair for `feed_video_frame(left_eye, frame_right=right_eye)`
(`process/drive_runner.StereoCamRun`), `law` the source's law beside the frame.

Кадры не прореживаются — плотность выбирает клетка глаза своим масштабом (`docs/eye.md` §4). Закон источника — из
своей калибровки (`process/stereo_calib.npz`: KL, DL, KR, DR, R, T с шахматной доски, `scripts/stereo_calib/`;
перезапустить при смене камеры или фокуса): база — |T|, угол поля — `2·atan(W/(2·fx))` от полного сенсора. Высоту
глаза калибровка не знает — она про установку, и её объявляет тот, кто камеру поставил (`EYE_H_M`): без неё этаж
места не мерит ни своего файла, ни рождения ямы (`Runtime._source_eye_h`), и первый же кадр падает.

Capture: opencv-python-headless via DirectShow in MJPEG — per-frame JPEG keeps high frequencies far better than
H.264, and uncompressed YUY2 at 2560×720 costs 3.7 MB a frame.
"""
from __future__ import annotations

import numpy as np
from utils.swallow import swallowed

#: высота глаза пары над полом, м — объявление установки (пара стои́т на столе), а не калибровки: ею этаж места
#: мерит путь тела (`Runtime._source_eye_h`)
EYE_H_M = 1.2


class StereoCamera:
    """Open a side-by-side stereo webcam; `read()` → (left_eye, right_eye) RGB, нативные; `law` — закон
    источника (угол поля · разнос глаз, м · высота глаза, м), None без калибровки."""

    def __init__(self, index: "int | None" = None, width: int = 2560, height: int = 720,
                 right_left: bool = True):
        import cv2
        self._cv2 = cv2
        self.right_left = bool(right_left)
        self.cap = self._open(index, int(width), int(height))
        self.law = self._law()

    @staticmethod
    def _law() -> "dict | None":
        """Закон источника: поле по фокусу и база по |T| (мм → м) — из калибровки, высота глаза — от установки
        (`EYE_H_M`). None — калибровки нет."""
        import math
        import os
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_calib.npz")
        if not os.path.exists(p):
            return None
        d = np.load(p)
        w = int(d["imsize"][0])
        fx = float(d["KL"][0, 0])
        return {"fov_deg": round(2.0 * math.degrees(math.atan(w / (2.0 * max(fx, 1e-9)))), 2),
                "baseline": round(float(np.linalg.norm(d["T"])) / 1000.0, 4),
                "eye_h": EYE_H_M}

    def _open(self, index, width, height):
        cv2 = self._cv2
        for idx in ([index] if index is not None else [0, 1, 2]):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)      # DirectShow — the Windows capture backend
            if not cap.isOpened():
                continue
            # порядок — часть запроса: формат просится после размера, иначе молча не берётся и камера остаётся в
            # несжатом YUY2; `cap.set` возвращает True в обоих случаях. Геометрия от формата не зависит — калибровка в силе.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for _ in range(6):
                cap.read()                                 # warm up — a cold first frame is dark
            ok, fr = cap.read()
            if ok and fr is not None and fr.shape[1] >= 2 * fr.shape[0]:   # wide 2:1 = side-by-side pair
                return cap
            cap.release()
        raise RuntimeError("no side-by-side stereo camera found (a wide 2:1 device on index 0-2)")

    def read(self):
        """→ (left_eye, right_eye) RGB uint8 в родном размере, or (None, None) on a dropped frame.
        Feed as `runtime.feed_video_frame(left_eye, frame_right=right_eye)`."""
        ok, fr = self.cap.read()
        if not ok or fr is None:
            return None, None
        w = fr.shape[1] // 2
        a, b = fr[:, :w], fr[:, w:]                         # left half, right half of the frame
        left, right = (b, a) if self.right_left else (a, b)  # RIGHT|LEFT camera → left EYE is the right half
        return (np.ascontiguousarray(left[..., ::-1]),       # cv2 is BGR → RGB, и ничего больше
                np.ascontiguousarray(right[..., ::-1]))

    def release(self):
        try:
            self.cap.release()
        except Exception:
            swallowed()
