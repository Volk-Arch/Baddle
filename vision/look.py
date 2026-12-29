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


EYE_TAU_S = 0.015  # время механического отклика глаза
_REST = (0.0, -float(np.radians(EYE_REST_DEG)))
_ORBIT = float(np.radians(EYE_ORBIT_DEG))
# Пик скорости при смене полного усилия с одного края орбиты на другой.
_MAX_SPEED = 2.0 * _ORBIT / (np.e * EYE_TAU_S)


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
        self.interrupt()

    def interrupt(self) -> None:
        self._sight = None
        self.eye = _REST
        self._velocity = np.zeros(2)
        self._sal_mem = None
        self._reflex = np.zeros(2)

    def reflex_effort(self) -> np.ndarray:
        """Врождённое рефлекторное усилие верхних бугорков на предыдущий стимул (0 при покое)."""
        return self._reflex.copy()

    @property
    def proprioception(self) -> np.ndarray:
        """Отклонение от покоя в долях доступного хода вправо и вверх."""
        x = np.subtract(self.eye, _REST)
        return x / (_ORBIT - np.sign(x) * _REST)

    def move(self, effort, dt: float) -> np.ndarray:
        """Усилие двух пар мышц за интервал → средняя скорость в долях предельной."""
        u = np.asarray(effort, dtype=float)
        if u.shape != (2,) or not np.all(np.abs(u) <= 1.) or not np.isfinite(dt) or dt < 0:
            raise ValueError("Invalid ocular effort or interval")
        if dt == 0:
            return np.zeros(2)
        # τ²x″ + 2τx′ + x = F. Пружина разряжена в покое, при полном
        # усилии натянута до края орбиты. Точное решение при удержании F.
        x = np.subtract(self.eye, _REST)
        force = _ORBIT * u - np.abs(u) * _REST
        r = dt / EYE_TAU_S
        decay = np.exp(-r)
        shift = (-np.expm1(-r) - r * decay) * (force - x) + dt * decay * self._velocity
        self._velocity = decay * ((1. - r) * self._velocity + r * (force - x) / EYE_TAU_S)
        angle = np.clip(self.eye + shift, -_ORBIT, _ORBIT)
        moved = angle - self.eye
        self.eye = tuple(map(float, angle))
        return moved / (dt * _MAX_SPEED)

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

        # Врождённый рефлекс саккады (верхние бугорки): приоритет живому движению и цвету
        # (руки, створки, яркие предметы), а не статичным серым стыкам стен/потолка.
        # Сам `see()` глаз не двигает — вектор готовится к следующему физическому шагу `move()`.
        raw_sal = (4.0 * np.abs(current) + 1.5 * np.abs(hue) + 0.15 * mag) * sight.seen
        if self._sal_mem is None or self._sal_mem.shape != raw_sal.shape or not same:
            self._sal_mem = np.zeros_like(raw_sal)
        nov = np.maximum(0.0, raw_sal - self._sal_mem)
        vis_vals = nov[sight.seen]
        if vis_vals.size > 4:
            med = float(np.median(vis_vals))
            mad = float(np.median(np.abs(vis_vals - med))) * 1.4826
            idx = int(np.argmax(nov))
            r_pk, s_pk = divmod(idx, nov.shape[1])
            if float(nov[r_pk, s_pk]) > med + max(2.5 * mad, 1e-4):
                ux, uy = cell_dirs(sight.ecc, sight.alpha)
                tgt = np.clip((g[0] + float(ux[r_pk, s_pk]), g[1] + float(uy[r_pk, s_pk])), -0.8 * _ORBIT, 0.8 * _ORBIT)
                dx = tgt - np.asarray(_REST)
                u_ref = np.clip(dx / (_ORBIT - np.sign(dx) * np.asarray(_REST)), -0.85, 0.85)
                self._reflex = 0.50 * self._reflex + 0.50 * u_ref
            else:
                self._reflex *= 0.80
        else:
            self._reflex *= 0.80
        # Привыкание к текущему стимулу (торможение возврата ~1.5 с) — взгляд не прилипает к стене
        self._sal_mem = 0.90 * self._sal_mem + 0.10 * raw_sal

        # Unit input impedance. Weak currents retain amplitude and phase,
        # while the transmitted power of each retinal band stays below one.
        bands = np.stack([mag, hue, current]).reshape(3, -1)
        power = np.sum(np.abs(bands) ** 2, axis=1, keepdims=True)
        features = (bands / np.sqrt(1.0 + power)).ravel()
        return {"sight": sight, "current": current, "features": features, "paired": bool(sight.paired), "gaze": g}
