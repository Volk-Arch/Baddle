"""Лёгкий 3D-мини-город без CARLA (`MiniStreetRun`) — стереопара на GPU с дорогой, домами и физикой тела."""
from __future__ import annotations

import math, time
import numpy as np
import torch
from world.sources import _RunBase

_H, _W, _FOV = 360, 640, 90.0
_LAW_BASE = {"fov_deg": _FOV, "toe": 0.0, "eye_h": 1.5647, "baseline": 0.12,
             "gravity": 9.81, "pivot": 2.44, "otolith": 1.14, "half": 0.9, "front": 2.1, "rear": 2.1}
_A_M, _B_M, _R_M, _ROAD_M, _SET_M = 72.0, 54.0, 8.0, 3.8, 2.2
_DT = 0.05


class _MiniCity:
    def __init__(self, seed: int = 1):
        from house.device import torch_device
        _t, dev = torch_device()
        self.dev = dev
        rng = np.random.default_rng(seed)
        segs = ((_R_M, 0.0, 0.0, _A_M - 2 * _R_M), (_A_M, _R_M, 0.5 * math.pi, _B_M - 2 * _R_M),
                (_A_M - _R_M, _B_M, math.pi, _A_M - 2 * _R_M), (0.0, _B_M - _R_M, 1.5 * math.pi, _B_M - 2 * _R_M))
        # 24 дома вдоль прямых + 4 угловых здания на внешних поворотах квартала (чтобы дорога упиралась в поворот,
        # а не в бесконечное пустое поле!)
        n_str, n_cor = 24, 4
        n = n_str + n_cor
        sizes = np.stack([rng.uniform(6.0, 9.0, n), rng.uniform(5.0, 8.0, n), rng.uniform(5.0, 12.0, n)], 1)
        boxes, k = [], 0
        for (x, y, psi, length) in segs:
            fx, fy, rx, ry = math.cos(psi), math.sin(psi), -math.sin(psi), math.cos(psi)
            for side in (-1.0, 1.0):
                for i in range(3):
                    w, d, h = sizes[k]
                    s = (i + 0.5) / 3.0 * length
                    off = side * (_ROAD_M + _SET_M + 0.5 * d)
                    cx, cy = x + fx * s + rx * off, y + fy * s + ry * off
                    ex, ey = (w, d) if abs(fx) > 0.5 else (d, w)
                    boxes.append((k, cx - ex / 2, cx + ex / 2, cy - ey / 2, cy + ey / 2, h))
                    k += 1
        # 4 угловых здания снаружи каждого поворота квартала (перекрывают прямой проезд в поле!)
        corners = (
            (_A_M + 7.5, -6.5, 11.0, 11.0, 11.0),
            (_A_M + 7.5, _B_M + 6.5, 11.0, 11.0, 10.0),
            (-7.5, _B_M + 6.5, 11.0, 11.0, 11.5),
            (-7.5, -6.5, 11.0, 11.0, 10.5),
        )
        for cx, cy, ex, ey, h in corners:
            boxes.append((k, cx - ex / 2, cx + ex / 2, cy - ey / 2, cy + ey / 2, h))
            k += 1
        self.boxes = np.array(boxes, dtype=float)
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
        self.c0, self.c1 = T(rng.uniform(0.35, 0.85, (n, 3))), T(rng.uniform(0.10, 0.45, (n, 3)))
        self.p1, self.p2 = T(rng.uniform(1.4, 2.8, n)), T(rng.uniform(1.4, 2.8, n))
        self.fam = torch.as_tensor(rng.integers(0, 4, size=n), device=dev)
        self.ground = T(rng.random((256, 256)))
        f = 0.5 * _W / math.tan(math.radians(_FOV) / 2.0)
        c = (torch.arange(_W, device=dev, dtype=torch.float32) + 0.5 - _W / 2.0) / f
        r = (torch.arange(_H, device=dev, dtype=torch.float32) + 0.5 - _H / 2.0) / f
        self.u, self.v = c[None, :].expand(_H, _W).reshape(-1), (-r)[:, None].expand(_H, _W).reshape(-1)
        self.b_t = T(self.boxes[:, 1:])

    def road_dist(self, x: float, y: float) -> float:
        q0 = abs(x - _A_M / 2.0) - (_A_M / 2.0 - _R_M)
        q1 = abs(y - _B_M / 2.0) - (_B_M / 2.0 - _R_M)
        return abs(math.hypot(max(q0, 0.0), max(q1, 0.0)) + min(max(q0, q1), 0.0) - _R_M)

    def hits_house(self, x: float, y: float) -> bool:
        return any((x0 - 1.0) <= x <= (x1 + 1.0) and (y0 - 1.0) <= y <= (y1 + 1.0) for _k, x0, x1, y0, y1, _h in self.boxes)

    def frame(self, x: float, y: float, psi: float, right_m: float) -> np.ndarray:
        dev = self.dev
        fx, fy, rx, ry = math.cos(psi), math.sin(psi), -math.sin(psi), math.cos(psi)
        ox, oy, oz = x + rx * right_m, y + ry * right_m, _LAW_BASE["eye_h"]
        dx, dy, dz = fx + self.u * rx, fy + self.u * ry, self.v
        n, eps = dx.numel(), 1e-9
        best = torch.full((n,), float("inf"), device=dev)
        box = torch.full((n,), -1, dtype=torch.long, device=dev)
        face_x = torch.zeros(n, dtype=torch.bool, device=dev)
        for j in range(len(self.boxes)):
            x0, x1, y0, y1, h = self.boxes[j, 1:]
            cx, cy = 0.5 * (x0 + x1) - ox, 0.5 * (y0 + y1) - oy
            if cx * cx + cy * cy > 6400.0 or cx * fx + cy * fy < -6.0:
                continue
            tx1, tx2 = (x0 - ox) / (dx + eps), (x1 - ox) / (dx + eps)
            ty1, ty2 = (y0 - oy) / (dy + eps), (y1 - oy) / (dy + eps)
            tz1, tz2 = (0.0 - oz) / (dz + eps), (h - oz) / (dz + eps)
            ax, ay = torch.minimum(tx1, tx2), torch.minimum(ty1, ty2)
            tn = torch.maximum(torch.maximum(ax, ay), torch.minimum(tz1, tz2))
            tf = torch.minimum(torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2)), torch.maximum(tz1, tz2))
            ok = (tn <= tf) & (tn > 0.0) & (tn < best)
            best, box, face_x = torch.where(ok, tn, best), torch.where(ok, torch.full_like(box, j), box), torch.where(ok, ax >= ay, face_x)
        rgb = torch.empty((n, 3), device=dev)
        rgb[:] = torch.stack([0.82 - 0.35 * dz.clamp(0, 1), 0.87 - 0.25 * dz.clamp(0, 1), 0.94 - 0.06 * dz.clamp(0, 1)], 1)
        tg = torch.where(dz < 0, -oz / torch.clamp(dz, max=-eps), torch.full_like(dz, float("inf")))
        gr = (tg < best) & (dz < 0)
        gx, gy = ox + tg[gr] * dx[gr], oy + tg[gr] * dy[gr]
        noise = self.ground[(gx / 0.35).long() % 256, (gy / 0.35).long() % 256]
        q0 = (gx - _A_M / 2.0).abs() - (_A_M / 2.0 - _R_M)
        q1 = (gy - _B_M / 2.0).abs() - (_B_M / 2.0 - _R_M)
        sd = (torch.sqrt(q0.clamp(min=0) ** 2 + q1.clamp(min=0) ** 2) + torch.maximum(q0, q1).clamp(max=0) - _R_M).abs()
        base = torch.where((sd < _ROAD_M)[:, None], torch.tensor([0.27, 0.27, 0.30], device=dev),
                           torch.where(((sd >= _ROAD_M) & (sd < _ROAD_M + 1.6))[:, None], torch.tensor([0.60, 0.58, 0.55], device=dev),
                                       torch.tensor([0.32, 0.46, 0.28], device=dev)))
        rgb[gr] = base * (0.86 + 0.28 * noise[:, None])
        hb = box >= 0
        if bool(hb.any()):
            j, t = box[hb], best[hb]
            hx, hy, hz = ox + t * dx[hb], oy + t * dy[hb], oz + t * dz[hb]
            fxm, Bk = face_x[hb], self.b_t[j]
            s = torch.where(fxm, hy - Bk[:, 2], hx - Bk[:, 0])
            a1, a2 = torch.frac(s / self.p1[j]), torch.frac(hz / self.p2[j])
            win = (a1 > 0.25) & (a1 < 0.75) & (a2 > 0.35) & (a2 < 0.8) & (hz > 1.0)
            alt = torch.where(self.fam[j] == 0, win, torch.where(self.fam[j] == 1, a2 < 0.5, a1 < 0.5))
            rgb[hb] = torch.where(alt[:, None], self.c1[j], self.c0[j]) * (0.72 + 0.28 * fxm.float()[:, None])
        return (rgb.clamp(0, 1) * 255).to(torch.uint8).reshape(_H, _W, 3).cpu().numpy()



def road_sensory_features(left_rgb: np.ndarray) -> np.ndarray:
    """Компактный 16-мерный зрительный профиль нижней половины поля зрения (дорога vs тротуар/газон/стена
    в 5 горизонтальных секторах от левого края до правого) — чистый вход глаза без GPS!"""
    arr = np.asarray(left_rgb, dtype=np.float32) / 255.0
    h = arr.shape[0]
    # Важно: берём только ЗЕМЛЮ строго ниже линии горизонта (`y >= 0.56·h`), чтобы стены домов
    # над горизонтом не путались с тёмным асфальтом!
    low = arr[int(h * 0.68): int(h * 0.94), :, :]
    mid = arr[int(h * 0.56): int(h * 0.68), :, :]
    feats, spans = [], []
    for band in (low, mid):
        r, g, b = band[..., 0], band[..., 1], band[..., 2]
        lum = (r + g + b) / 3.0
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        road = (lum > 0.16) & (lum < 0.40) & (sat < 0.06)
        feats.extend(float(c.mean()) if c.size else 0. for c in np.array_split(road, 5, axis=1))
        # Одинаковые доли асфальта могут соответствовать сплошной дороге и разрывам.
        # Нули на краях замыкают каждую полосу отдельно, даже у границы кадра.
        edges = np.diff(road.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
        widths = np.nonzero(edges < 0)[1] - np.nonzero(edges > 0)[1]
        spans.append(float(widths.max(initial=0)) / max(1, road.shape[1]))
    f_low, f_mid = feats[:5], feats[5:10]
    # В кадре сектор 0 = лево, сектор 4 = право; в _MiniCity rx=(-sin,cos) => право в кадре = +psi (steer > 0)!
    feats.extend([
        (f_low[3] + f_low[4]) - (f_low[0] + f_low[1]),
        (f_mid[3] + f_mid[4]) - (f_mid[0] + f_mid[1]),
        f_mid[2] - 0.5 * (f_mid[0] + f_mid[4]),
        f_low[2] - 0.5 * (f_low[0] + f_low[4]),
        spans[1], spans[0],
    ])
    return np.asarray(feats, dtype=np.float32)


class MiniStreetRun(_RunBase):
    """Автономное вождение Baddle в 3D-мини-городе: стереопара + рефлекс пути + 10D сенсомоторная петля `MM`."""

    def __init__(self, rt, seed: int = 1):
        self._init_readout(rt)
        self._city = _MiniCity(seed=seed)
        self.x, self.y, self.psi, self.v = _R_M + 2.0, 0.0, 0.0, 0.0
        self.steer, self.throttle, self.neck = 0.0, 0.0, 0.0
        self.gear = 1.0
        self._stuck_s = 0.0
        self._rev_s = 0.0
        self._prev_off = False
        self._last_cue = None
        self.stats = {"speed": 0.0, "dist": 0.0, "hits": 0, "on_road": True}

    def step_once(self) -> tuple[np.ndarray, bool]:
        if self._rev_s > 0.0:
            self._rev_s = max(0.0, self._rev_s - _DT)
            self.gear = -1.0
        else:
            self.gear = 1.0
        if self.gear > 0.0:
            a = 4.0 * max(0.0, self.throttle) - 6.0 * max(0.0, -self.throttle) - 0.35 * self.v
            v_new = max(0.0, min(7.2, self.v + a * _DT))
        else:
            a = -3.0 * max(0.25, abs(self.throttle)) - 0.5 * self.v
            v_new = max(-3.2, min(0.0, self.v + a * _DT))
        g_lon = (v_new - self.v) / _DT
        self.v = v_new
        yaw_rate = (self.v / 2.7) * math.tan(0.60 * max(-1.0, min(1.0, self.steer)))
        self.psi = (self.psi + yaw_rate * _DT) % (2.0 * math.pi)
        nx, ny = self.x + self.v * math.cos(self.psi) * _DT, self.y + self.v * math.sin(self.psi) * _DT
        touch = self._city.hits_house(nx, ny)
        if touch:
            self.v = 0.0
            self.stats["hits"] += 1
            self._stuck_s += _DT
            if self._stuck_s >= 0.25:
                self._rev_s = 1.3
                self._stuck_s = 0.0
        else:
            self._stuck_s = max(0.0, self._stuck_s - _DT)
            self.stats["dist"] += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
        rd = self._city.road_dist(self.x, self.y)
        off_road = rd > _ROAD_M
        g_vert = 9.81 + (12.0 if (off_road and not self._prev_off and abs(self.v) > 0.4)
                         else (3.0 * min(1.0, abs(self.v) / 4.0) if off_road else 0.0))
        self._prev_off = off_road
        self.stats["speed"] = round(abs(self.v), 1)
        self.stats["on_road"] = not off_road

        law = dict(_LAW_BASE, t=round(self.sim_time, 3), g_lon=g_lon, g_lat=self.v * yaw_rate, g_vert=g_vert,
                   yaw_rate=yaw_rate, steer=self.steer, throttle=self.throttle, neck=self.neck, gear=self.gear)
        cmd = self.rt.thin(law, touch, _DT)
        base_steer, base_thr = float(cmd["steer"]), float(cmd["throttle"])
        self.neck = max(-1.1, min(1.1, self.neck + float(cmd["neck"]) * _DT))

        view_psi = self.psi + self.neck + (math.pi if self.gear < 0.0 else 0.0)
        left = self._city.frame(self.x, self.y, view_psi, 0.0)
        right = self._city.frame(self.x, self.y, view_psi, _LAW_BASE["baseline"])
        tr = self.rt.see(left, right, law, _DT)
        self.rt.live(_DT)

        # 10D сенсомоторная петля `MM`: тело чувствует гладкий асфальт (+) vs тряску/удар (-), без GPS!
        if self._last_cue is not None:
            rew = -0.95 if touch else (-0.75 if off_road else min(1.0, 0.35 + 0.65 * (max(0.0, self.v) / 6.0) * (1.0 - 0.5 * (rd / _ROAD_M))))
            self.rt.motor_step(["руль", "газ"], cue=self._last_cue, reward=rew, explore=0.0)
        feat = road_sensory_features(left)
        with self.rt._core:
            cue_ph = self.rt.substrate.belief_core.project(feat)
        self._last_cue = cue_ph
        m_pulls = self.rt.motor_step(["руль", "газ"], cue=cue_ph, reward=0.0, explore=0.18 if off_road else 0.04)
        # На кадре (с учётом поворота головы `neck`!) тёмный асфальт показывает открытую дорогу:
        # В _MiniCity правый поворот в кадре = +psi (steer > 0); если дорога уходит правее → asym > 0 → steer > 0!
        # Когда голова (`neck`) повёрнута вбок, угол дороги в системе тела = asym_road + neck (смягчаем рывки шеи).
        center_road = float(feat[7])
        asym_road = 0.65 * float(feat[11]) + 0.35 * float(feat[10])
        vis_curve = max(-0.95, min(0.95, 1.35 * asym_road + 0.55 * self.neck))
        # На чистой дороге рефлекторный `base_steer` и `m_pulls` могут давать ранние пробы в сторону —
        # плавно сводим 10D моторный отклик `MM` со зрительной асимметрией дороги (0 GPS, 0 координат!).
        self.steer = max(-1.0, min(1.0, 0.15 * base_steer + 0.30 * m_pulls["руль"] + 0.85 * vis_curve))
        # Скорость сама сбавляется перед крутым поворотом (когда по центру асфальт кончается или руль вывернут)
        turn_slow = max(0.30, 1.0 - 0.60 * abs(self.steer))
        open_drive = max(0.32, min(0.90, (0.38 + 0.65 * center_road) * turn_slow))
        self.throttle = max(-1.0, min(1.0, 0.80 * open_drive + 0.20 * m_pulls["газ"]))
        self.paired = bool(tr["paired"])
        return left, touch

    def _loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                left, _touch = self.step_once()
                self._tick_done(left, _DT)
                rem = _DT - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        except Exception as e:
            self._fail(e, "mini_city: ")

    def state(self) -> dict:
        return {**super().state(), "mode": "mini_city", "stats": dict(self.stats)}
