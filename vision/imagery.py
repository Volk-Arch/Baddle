"""Внутренние визуальные образы (`VisualCortex` — обратная сетчатка V1) и живой 10D проектор волны для UI."""
from __future__ import annotations

import io
import numpy as np
from PIL import Image

from house.device import torch_device
from memory.crystal import N_UNITS
from vision.eye import default_eye, parvo_eye
from vision.optics import CAM, focal

IMG_SZ = 32


def _resize_rgb(frame: np.ndarray, sz: int = IMG_SZ, box=None) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = np.clip(arr[..., :3], 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).resize((sz, sz), Image.Resampling.BILINEAR, box=box)
    return np.asarray(im, dtype=np.float32) / 255.0


def _crop_fovea_rgb(frame: np.ndarray, cx_norm: float = 0.5, cy_norm: float = 0.5,
                    view_mask=None, fov_deg: float = CAM[1]) -> np.ndarray:
    """Апертура вида как в view_at — радиус по телесному углу сгруппированных клеток, минимум фовея."""
    arr = np.asarray(frame)
    h, w = arr.shape[:2]
    radius = float(default_eye().thf)
    if view_mask is not None:
        area = view_mask.sum(dim=1).detach().cpu().numpy() @ parvo_eye().area()
        radius = max(radius, float(np.sqrt(area / np.pi)))
    x, y = cx_norm * w, cy_norm * h
    f = focal(fov_deg, w)
    # Локальный масштаб вне оси камеры: производная f·tg(θ) равна f·(1 + tg²(θ)).
    d = f * np.tan(radius)
    dx, dy = d * (1 + ((x - w / 2) / f) ** 2), d * (1 + ((y - h / 2) / f) ** 2)
    left, top = max(0., x - dx), max(0., y - dy)
    right, bottom = min(w, x + dx), min(h, y + dy)
    # Дробные границы сохраняют сдвиги взгляда меньше пикселя.
    x0, y0 = int(left), int(top)
    crop = arr[y0:int(np.ceil(bottom)), x0:int(np.ceil(right))]
    return _resize_rgb(crop, box=(left - x0, top - y0, right - x0, bottom - y0))


class VisualCortex:
    """Обратная сетчатка V1 на 10D квазикристалле + живой рендер 10D волны для веб-интерфейса."""

    def __init__(self, n: int = N_UNITS):
        self.n = int(n)
        self.sz = IMG_SZ
        self.D = self.sz * self.sz * 3
        # A stride through the crystal aliases unrelated phases on recall.
        # Allocate the full aperture only when a picture actually arrives.
        self.M_vis = None
        self._seen_keys: set[str] = set()
        self._has_vis = False
        self._proj_xy = None

    def _to_wave(self, wave):
        torch, dev = torch_device()
        if hasattr(wave, "numel"):
            z = wave.to(dev)
            z = z.to(torch.complex64) if z.is_complex() else torch.exp(1j * z.to(torch.float32)).to(torch.complex64)
        else:
            arr = np.asarray(wave)
            z = torch.as_tensor(arr, device=dev, dtype=torch.complex64) if np.iscomplexobj(arr) else torch.exp(
                1j * torch.as_tensor(arr[: self.n], device=dev, dtype=torch.float32)
            ).to(torch.complex64)
        nrm = torch.linalg.vector_norm(z).clamp_min(1e-9)
        return z * (float(np.sqrt(self.n)) / nrm)

    def imprint(self, key: str, wave, frame: np.ndarray, cx_norm: float = 0.5, cy_norm: float = 0.5,
                full_frame: bool = False, *, view_mask=None, fov_deg: float = CAM[1]) -> None:
        if frame is None:
            return
        rgb = (_resize_rgb(frame, self.sz) if full_frame else
               _crop_fovea_rgb(frame, cx_norm, cy_norm, view_mask, fov_deg))
        torch, dev = torch_device()
        z = self._to_wave(wave)
        if self.M_vis is None:
            self.M_vis = z.new_zeros((self.D, self.n))
        v_flat = torch.as_tensor(rgb.reshape(-1), dtype=torch.float32, device=dev)
        # Адрес движется вместе с непрерывным взглядом. Записываем только
        # остаток от уже восстановленного образа, включая его мнимую часть.
        error = v_flat - self.M_vis @ z
        self.M_vis.addr_(error / torch.vdot(z, z).real.clamp_min(1e-12), z.conj())
        self._seen_keys.add(key)
        self._has_vis = True

    def imagine(self, wave) -> np.ndarray:
        """Обратная сетчатка V1: проецирует 10D волну `H(t)` обратно в RGB-картинку `(32, 32, 3)` uint8."""
        if not self._has_vis or wave is None:
            return np.zeros((self.sz, self.sz, 3), dtype=np.uint8)
        torch, _dev = torch_device()
        nrm = float(torch.linalg.vector_norm(wave)) if hasattr(wave, "numel") else float(np.linalg.norm(wave))
        if nrm <= 1e-6:
            return np.zeros((self.sz, self.sz, 3), dtype=np.uint8)
        z = self._to_wave(wave)
        rec = torch.real(self.M_vis @ z).clamp(0.0, 1.0).reshape(self.sz, self.sz, 3).cpu().numpy()
        return (rec * 255.0).astype(np.uint8)

    def imagine_jpeg(self, wave, out_size: int = 192) -> bytes:
        im = Image.fromarray(self.imagine(wave)).resize((out_size, out_size), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def crystal_jpeg(self, H, H_play=None, H_echo=None, size: int = 240) -> bytes:
        """Живая 2D-проекция 10D квазикристалла Z[τ]¹⁰ (цвет = фаза волны, золото = H_play) → JPEG."""
        if self._proj_xy is None:
            from memory.crystal import crystal
            r, L = (1.98, 3.2) if self.n <= 18000 else (2.06, 3.5)
            while True:
                pts = crystal([(-L, L)] * 4 + [(-1.0, 1.0)] * 6, r)
                if len(pts) >= self.n:
                    break
                r += 0.12
                L += 0.35
            pts = pts[: self.n]
            rng = np.random.default_rng(7)
            a1, a2 = rng.standard_normal(10), rng.standard_normal(10)
            a1 /= np.linalg.norm(a1)
            a2 -= np.dot(a2, a1) * a1
            a2 /= np.linalg.norm(a2)
            x, y = pts @ a1, pts @ a2
            x = (x - x.min()) / (x.max() - x.min() + 1e-9)
            y = (y - y.min()) / (y.max() - y.min() + 1e-9)
            self._proj_xy = (
                np.clip((x * (size - 16) + 8).astype(np.int32), 0, size - 1),
                np.clip((y * (size - 16) + 8).astype(np.int32), 0, size - 1),
                size,
            )
        px, py, sz = self._proj_xy
        h = H.detach().cpu().numpy() if hasattr(H, "detach") else np.asarray(H)
        amp, ang = np.abs(h), np.angle(h)
        p90 = float(np.percentile(amp, 90)) + 1e-9
        v = np.clip((amp / (1.8 * p90)) ** 0.55, 0.16, 1.0)
        hue = (ang + np.pi) / (2.0 * np.pi)
        r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0.0, 1.0)
        g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0.0, 1.0)
        b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=-1) * v[:, None] * 255.0
        if H_play is not None:
            hp = np.abs(H_play.detach().cpu().numpy() if hasattr(H_play, "detach") else np.asarray(H_play))
            pm = float(hp.max())
            if pm > 1e-3:
                rgb = np.clip(rgb + np.clip(hp / (0.65 * pm), 0.0, 1.0)[:, None] * np.array([255.0, 200.0, 65.0]), 0.0, 255.0)
        if H_echo is not None:
            he = np.abs(H_echo.detach().cpu().numpy() if hasattr(H_echo, "detach") else np.asarray(H_echo))
            em = float(he.max())
            if em > 1e-3:
                rgb = np.clip(rgb + np.clip(he / (0.65 * em), 0.0, 1.0)[:, None] * np.array([70.0, 225.0, 255.0]), 0.0, 255.0)
        canvas = np.full((sz, sz, 3), 10, dtype=np.float32)
        np.maximum.at(canvas, (py, px), rgb)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            np.maximum.at(canvas, (np.clip(py + dy, 0, sz - 1), np.clip(px + dx, 0, sz - 1)), rgb * 0.65)
        buf = io.BytesIO()
        Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=86)
        return buf.getvalue()

    def to_dict(self) -> dict:
        return {"n": self.n, "seen": sorted(self._seen_keys), "M_vis": self.M_vis.cpu().numpy() if self._has_vis else None}

    @classmethod
    def from_dict(cls, d: dict) -> "VisualCortex":
        inst = cls(n=int(d["n"]))
        inst.load(d)
        return inst

    def load(self, d: "dict | None") -> None:
        if not d:
            return
        torch, dev = torch_device()
        self._seen_keys = set(d["seen"]) if "seen" in d else set()
        mv = d["M_vis"] if "M_vis" in d else None
        if mv is not None:
            mv = np.asarray(mv)
            if mv.shape in ((self.D, self.n), (self.D, min(1024, self.n))):
                matrix = torch.as_tensor(mv, dtype=torch.complex64, device=dev)
                if matrix.shape[1] != self.n:
                    step = self.n // matrix.shape[1]
                    self.M_vis = matrix.new_zeros((self.D, self.n))
                    self.M_vis[:, :step * matrix.shape[1]:step] = matrix
                else:
                    self.M_vis = matrix
                self._has_vis = bool(torch.any(self.M_vis != 0))
