"""Зрение Baddle-Zero: лог-полярная сетчатка (`vision.eye` + `vision.optics`) + ток движения Рейхардта."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from house.device import torch_device
from vision.eye import (
    EYE_ORBIT_DEG,
    EYE_REST_DEG,
    ORIENTS,
    cell_dirs,
    default_eye,
    parvo_eye,
    source_of,
)
from vision.optics import frames, optics_of


def retinal_current(previous, current) -> np.ndarray:
    """Знаковый двухмасштабный ток движения на общей апертуре (фаза Габоров + огибающая Рейхардта)."""
    common = previous.seen & current.seen
    z0, z1 = previous.z, current.z
    area = z0.real * z1.imag - z0.imag * z1.real
    phase_flow = (area * np.exp(-1j * np.arange(ORIENTS) * np.pi / ORIENTS)).sum(-1)

    env0 = np.abs(z0).sum(-1) * common
    env1 = np.abs(z1).sum(-1) * common
    ux, uy = cell_dirs(current.ecc, current.alpha)
    reach = np.zeros_like(phase_flow)
    for step in (1, 2):
        c_r = common[:-step, :] & common[step:, :]
        j_r = (env0[:-step, :] * env1[step:, :] - env1[:-step, :] * env0[step:, :]) * c_r
        dir_r = (ux[step:, :] - ux[:-step, :]) + 1j * (uy[step:, :] - uy[:-step, :])
        dir_r = dir_r / np.maximum(np.abs(dir_r), 1e-9)
        reach[:-step, :] += 0.5 * j_r * dir_r
        reach[step:, :] += 0.5 * j_r * dir_r

        c_s = common & np.roll(common, -step, axis=1)
        j_s = (env0 * np.roll(env1, -step, axis=1) - env1 * np.roll(env0, -step, axis=1)) * c_s
        dir_s = (np.roll(ux, -step, axis=1) - ux) + 1j * (np.roll(uy, -step, axis=1) - uy)
        dir_s = dir_s / np.maximum(np.abs(dir_s), 1e-9)
        reach += 0.5 * j_s * dir_s
        reach += 0.5 * np.roll(j_s * dir_s, step, axis=1)

    out = np.where(common, phase_flow + 0.5 * reach, 0.0)
    edge = current.edge
    ring_area = np.pi * (edge[1:] ** 2 - edge[:-1] ** 2) / current.z.shape[1]
    weight = np.where(common, ring_area[:, None], 0.0)
    total = float(weight.sum())
    if total <= 1e-12:
        return np.zeros_like(out, dtype=np.complex64)
    return (out * np.sqrt(weight / total)).astype(np.complex64)


class Vision:
    """Чистая лог-полярная сетчатка: стереопара → Габоры + цвет + ток Рейхардта → `ZeroCore`."""

    def __init__(self):
        self._sight = None
        self.eye = (0.0, -float(np.radians(EYE_REST_DEG)))

    def interrupt(self) -> None:
        self._sight = None

    def see(self, frame, frame_right=None, law: dict | None = None, *, gaze=None) -> dict:
        torch, dev = torch_device()
        law = law or {"fov_deg": 90.0, "toe": 0.0}
        fr = frames(np.asarray(frame), None if frame_right is None else np.asarray(frame_right), **optics_of(law))
        src = source_of(fr)
        g = self.eye if gaze is None else (float(gaze[0]), float(gaze[1]))
        same = self._sight is not None and self._sight.source == src and self._sight.paired == (fr.right is not None)
        verge = self._sight.verge_for(g) if same else 0.0

        coarse, fine = default_eye(), parvo_eye()
        inp = torch.tensor([g[0], g[1], verge], dtype=torch.float64, device=dev)
        out = coarse.look_spec(fr, fine).fn(inp)
        sight = coarse.sight_of(SimpleNamespace(out=out, fr=fr, g=g, v=verge, source=src))
        current = retinal_current(self._sight, sight) if same else np.zeros((coarse.rings, coarse.spokes), dtype=np.complex64)
        self._sight = sight

        mag = np.abs(sight.z).sum(-1).astype(np.float32) * sight.seen
        fhue = sight.fine.hue.detach().cpu().numpy() if sight.fine is not None and sight.fine.hue is not None else None
        if fhue is not None:
            pr = coarse.parent_of(fine).cpu().numpy()
            hue_c = np.zeros(coarse.rings * coarse.spokes, dtype=np.complex64)
            cnt = np.maximum(np.bincount(pr, minlength=hue_c.size), 1)
            hue_c.real = np.bincount(pr, weights=fhue.real.ravel(), minlength=hue_c.size) / cnt
            hue_c.imag = np.bincount(pr, weights=fhue.imag.ravel(), minlength=hue_c.size) / cnt
            hue = hue_c.reshape(coarse.rings, coarse.spokes)
        else:
            hue = np.zeros((coarse.rings, coarse.spokes), dtype=np.complex64)

        sal = mag + 2.0 * np.abs(current) + np.abs(hue)
        if np.any(sal > 0.0):
            ux, uy = cell_dirs(sight.ecc, sight.alpha, g)
            w = sal * sight.seen
            ws = float(w.sum())
            if ws > 1e-9:
                tx, ty = float((w * ux).sum() / ws), float((w * uy).sum() / ws)
                lim = float(np.radians(EYE_ORBIT_DEG))
                self.eye = (
                    float(np.clip(0.75 * g[0] + 0.25 * tx, -lim, lim)),
                    float(np.clip(0.75 * g[1] + 0.25 * ty, -lim, lim)),
                )

        features = np.concatenate([
            (mag / (float(np.linalg.norm(mag)) + 1e-6)).astype(np.complex64).ravel(),
            (hue / (float(np.linalg.norm(hue)) + 1e-6)).ravel(),
            (current / (float(np.linalg.norm(current)) + 1e-6)).ravel(),
        ])
        return {"sight": sight, "current": current, "features": features, "paired": bool(sight.paired), "gaze": self.eye}
