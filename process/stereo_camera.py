"""StereoCamera — physical side-by-side stereo capture: the third source of the eye's ONE input, a pair.

A wide side-by-side USB stereo camera puts BOTH eyes in one frame; this splits them into
(left_eye, right_eye) for `feed_video_frame(left_eye, frame_right=right_eye)` — the eye earns depth
from the pair the same way it does from the simulator's and the record's (`process/drive_runner.
StereoCamRun`), and reads the source's law (`law`) beside the frame.

⚠ THIS camera is **RIGHT|LEFT** — the physical LEFT eye is the RIGHT half of the frame. The
the disparity sign convention needs that split; a probe pinned it (keyboard reads near, wall far
ONLY this way; the naïve L|R split read the blank wall as «near»). `right_left=True` bakes it in.

⭐ КАМЕРА НЕ ПРОРЕЖИВАЕТ. Плотность выбирает КЛЕТКА своим масштабом — это её работа, а не
источника (`docs/eye.md` §1: «больше клеток берётся ПЛОТНЕЕ КАМЕРОЙ, а не правкой числа»). Здесь
стоя́ло `RETINA_W, RETINA_H = 256, 144` — числа ПРЕЖНЕГО органа, доставшиеся от эпохи назначенной
сетчатки, — и они делали пиксель источника ВТРОЕ грубее объявленного глазу (0.2555° против
0.0879°): фовея в 0.30° укладывалась в ОДИН отсчёт, и читать её было нечем. Мерено на живом кадре:
колец с НЕЗАВИСИМЫМ измерением 10 из 22 против 16, средний вес независимости 0.652 против 0.870.

⊙⊙⊙ ГЕОМЕТРИЯ ОБЪЯВЛЯЕТСЯ ИЗ СОБСТВЕННОЙ КАЛИБРОВКИ, а не задаётся числом (`process/stereo_calib.npz`:
KL,DL,KR,DR,R,T from a chessboard run — `scripts/stereo_calib/`; re-run it if the camera or focus
changes). В `T` лежит вектор между камерами — та самая БАЗА, измеренная по шахматной доске, а в `KL`
фокус в пикселях, откуда выводится УГОЛ ПОЛЯ: `fov = 2·atan(W/(2·fx))`. Обе входят в дальность из
плоскости пола и в предел стерео `f·b`, и обе у физической пары СВОИ — задавать их умолчанием
значило бы врать про железо. ⚠ Угол берётся от ПОЛНОГО сенсора: он свойство оптики и от уменьшения
кадра не меняется. Высоту глаза калибровка не знает — она про установку, не про камеру.
⊗ Калибровка объявляла угол и разнос через `set_optics` — снято 08-27: читателей у объявления не
было. Живой контракт источника едет в `depth_law` рядом с кадром.
⊗ Карты ректификации и `Q` (плотная глубина SGBM: 13% → 41% на столе, проба 07-07) сняты 09-13:
звонящих нет — пара читается биением самим глазом, ректифицированный кадр ему не нужен.

Capture is opencv-python-headless (requirements.txt) via DirectShow, and the pair is asked for in
MJPEG — per-frame JPEG keeps hi-freq far better than an H.264 stream, and uncompressed YUY2 at
2560×720 costs 3.7 MB a frame. The sim provides synthetic stereo without any of this.
"""
from __future__ import annotations

import numpy as np
from utils.swallow import swallowed


class StereoCamera:
    """Open a side-by-side stereo webcam; `read()` → (left_eye, right_eye) RGB, НАТИВНЫЕ; `law` — закон
    источника из калибровки (угол поля · разнос глаз, м), None без калибровки."""

    def __init__(self, index: "int | None" = None, width: int = 2560, height: int = 720,
                 right_left: bool = True):
        import cv2
        self._cv2 = cv2
        self.right_left = bool(right_left)
        self.cap = self._open(index, int(width), int(height))
        self.law = self._law()

    @staticmethod
    def _law() -> "dict | None":
        """Закон источника ИЗ КАЛИБРОВКИ: поле по фокусу, база по |T|. None — калибровки нет."""
        import math
        import os
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_calib.npz")
        if not os.path.exists(p):
            return None
        d = np.load(p)
        w = int(d["imsize"][0])
        fx = float(d["KL"][0, 0])
        return {"fov_deg": round(2.0 * math.degrees(math.atan(w / (2.0 * max(fx, 1e-9)))), 2),
                "baseline": round(float(np.linalg.norm(d["T"])) / 1000.0, 4)}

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
            # и читать его бесполезно (честно спрашивать камеру, чем она СТАЛА — `CAP_PROP_FOURCC` назад
            # в буквы; читателя у ответа не было, снято 09-13). Геометрия при смене формата не меняется
            # (мерено фазовой корреляцией: сдвиг < 0.07 px в каждой половине порознь) ⇒ калибровка в силе.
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
        """→ (left_eye, right_eye) RGB uint8 В РОДНОМ РАЗМЕРЕ, or (None, None) on a dropped frame.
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
