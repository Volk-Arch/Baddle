"""StereoCamera — physical side-by-side stereo webcam (RIGHT|LEFT in one frame; the disparity sign rests on that split),
source of `StereoCamRun`. Кадры не прореживаются — плотность выбирает клетка глаза своим масштабом (`docs/eye.md` §4).
Закон источника — калибровка (`world/stereo_calib.npz`, `scripts/stereo_calib/`; перезапустить при смене камеры или
фокуса); высоту глаза объявляет установка.
"""
from __future__ import annotations

import numpy as np
from house.swallow import swallowed

#: высота глаза пары над полом, м — объявление установки, не калибровки; тело меряет путь в высотах глаза, в метры его
#:   переводят только приборы судьи
EYE_H_M = 1.2


class StereoCamera:
    """`read()` → (left_eye, right_eye) RGB, нативные; `law` — поле, база, высота глаза; None без калибровки."""

    def __init__(self, index: "int | None" = None, width: int = 2560, height: int = 720,
                 right_left: bool = True):
        import cv2
        self._cv2 = cv2
        self.right_left = bool(right_left)
        self.cap = self._open(index, int(width), int(height))
        self.law = self._law()

    @staticmethod
    def _law() -> "dict | None":
        """Поле `2·atan(W/(2·fx))`, база |T| (мм → м), высота `EYE_H_M`."""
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
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                continue
            # MJPEG — после размера, иначе молча остаётся YUY2 (`set` вернёт True); геометрия от формата не зависит
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for _ in range(6):
                cap.read()                                 # warm up — a cold first frame is dark
            ok, fr = cap.read()
            if ok and fr is not None and fr.shape[1] >= 2 * fr.shape[0]:   # 2:1 = side-by-side
                return cap
            cap.release()
        raise RuntimeError("no side-by-side stereo camera found (a wide 2:1 device on index 0-2)")

    def read(self):
        """→ (left_eye, right_eye) RGB uint8 в родном размере, or (None, None) on a dropped frame."""
        ok, fr = self.cap.read()
        if not ok or fr is None:
            return None, None
        w = fr.shape[1] // 2
        a, b = fr[:, :w], fr[:, w:]
        left, right = (b, a) if self.right_left else (a, b)  # RIGHT|LEFT → left eye is the right half
        return (np.ascontiguousarray(left[..., ::-1]),       # BGR → RGB, и ничего больше
                np.ascontiguousarray(right[..., ::-1]))

    def release(self):
        try:
            self.cap.release()
        except Exception:
            swallowed()
