"""StereoCamera — physical side-by-side stereo capture for the substrate's depth path.

A wide side-by-side USB stereo camera puts BOTH eyes in one frame; this splits them into
(left_eye, right_eye) so the caller does `feed_video_frame(left_eye, frame_right=right_eye)`
→ `_disparity` → `_last_nearness`. NO new substrate code — the depth chain (process/video
`_disparity`, numpy, no cv2) is already wired; this only feeds it a real pair.

⚠ THIS camera is **RIGHT|LEFT** — the physical LEFT eye is the RIGHT half of the frame. The
`_disparity` sign convention needs that split; a probe pinned it (keyboard reads near, wall far
ONLY this way; the naïve L|R split read the blank wall as «near»). `right_left=True` bakes it in.

Capture is opencv-python-headless (requirements.txt) via DirectShow + MJPEG (per-frame JPEG keeps
hi-freq far better than an H.264 stream). The sim provides synthetic stereo without any of this.
"""
from __future__ import annotations

import numpy as np

RETINA_W, RETINA_H = 256, 144        # the substrate's retina — the pair is fed at this size


class StereoCamera:
    """Open a side-by-side stereo webcam; `read()` → (left_eye, right_eye) retina-sized RGB."""

    def __init__(self, index: "int | None" = None, width: int = 2560, height: int = 720,
                 right_left: bool = True, retina: "tuple[int, int]" = (RETINA_W, RETINA_H)):
        import cv2
        self._cv2 = cv2
        self.right_left = bool(right_left)
        self.retina = (int(retina[0]), int(retina[1]))
        self.cap = self._open(index, int(width), int(height))

    def _open(self, index, width, height):
        cv2 = self._cv2
        for idx in ([index] if index is not None else [0, 1, 2]):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)      # DirectShow — the Windows capture backend
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # MJPEG → the wide stereo modes
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            for _ in range(6):
                cap.read()                                 # warm up — a cold first frame is dark
            ok, fr = cap.read()
            if ok and fr is not None and fr.shape[1] >= 2 * fr.shape[0]:   # wide 2:1 = side-by-side pair
                return cap
            cap.release()
        raise RuntimeError("no side-by-side stereo camera found (a wide 2:1 device on index 0-2)")

    def _to_retina(self, bgr):
        from PIL import Image
        rgb = np.ascontiguousarray(bgr[..., ::-1])         # cv2 is BGR → RGB
        return np.asarray(Image.fromarray(rgb).resize(self.retina))

    def read(self):
        """→ (left_eye, right_eye) retina-sized RGB uint8, or (None, None) on a dropped frame.
        Feed as `runtime.feed_video_frame(left_eye, frame_right=right_eye)`."""
        ok, fr = self.cap.read()
        if not ok or fr is None:
            return None, None
        w = fr.shape[1] // 2
        a, b = fr[:, :w], fr[:, w:]                         # left half, right half of the frame
        left, right = (b, a) if self.right_left else (a, b)  # RIGHT|LEFT camera → left EYE is the right half
        return self._to_retina(left), self._to_retina(right)

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _demo(n: int = 20):
    """Live: feed the physical camera to a fresh substrate, print its felt nearness per frame.
    Run: .venv/Scripts/python.exe -m process.stereo_camera"""
    import os
    import time
    os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    with StereoCamera() as cam:
        for i in range(n):
            left, right = cam.read()
            if left is None:
                break
            t = time.time()
            tr = rt.feed_video_frame(left, frame_right=right)
            print(f"frame {i:>2}: nearness={tr.get('nearness'):+.2f}  n_obj={tr.get('n_objects')}  "
                  f"{(time.time() - t) * 1000:.0f}ms")


if __name__ == "__main__":
    _demo()
