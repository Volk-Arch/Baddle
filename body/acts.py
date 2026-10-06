"""ДВЕ ВОЛНЫ — что делает мой акт (`docs/acts.ru.md`): поле несёт продолжение, акт — целевую волну (продолжение через прожитый
ответ звена); тяга — их разница, совпали — приезд; непрожитое звено ждёт пустоты — тянет целиком. Учит только мир: пара «до →
что мир дал», своей тягой (Held & Hein); удар пары не даёт. Звенья двух родов называет закон источника: ТОЛЧОК (`act`) меняет
вид под взглядом, ТЯГА (`pull`) ведёт моё туда, куда смотрит глаз. Звено пробует само в мере усталости «не приезжаю» (закон
усталости мысли); приезд — сладкое мира — гасит пробы.
"""
from __future__ import annotations

import numpy as np

from house.laws import HALF_SATURATED, TWO_PI, out_of_ordinary
from house.laws import unit_rows as _unit
from body.cerebellum import LAGS, MIN_LIVED, PULLED, _forget


class Acts:
    """Целевые волны звеньев против продолжения; своего в ядре мысли нет — прожитое: отображения толчков и мышцы тяг."""

    def __init__(self, rt):
        self.rt = rt
        self._form: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, часы пары]: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое
        self._dof = None                 # [звенья тяг, Σ x·xᵀ, Σ x·fᵀ, часы]: тяги → ход держимого
        self.where = None                # моя вещь (x, y рад, система головы); None — не видел её хода от тяги
        self._try = None                 # пробы звеньев, доля диапазона
        self._unarrived = 0.0            # «не приезжаю», мигов
        self._rng = np.random.default_rng(0)
        self._now = None                 # (вид, взгляд) этого мига; None — глаз прыгнул
        self._geo = None                 # мелкие клетки: углы, телесный угол — на устройстве взгляда

    # ── переживает сон: процедурная память, как мышцы ──
    def to_dict(self) -> dict:
        return {"form": {k: [f[0].tolist(), f[1].tolist()] for k, f in self._form.items()},
                "dof": None if self._dof is None else [list(self._dof[0]), self._dof[1].tolist(), self._dof[2].tolist()]}

    def from_dict(self, d: dict) -> None:
        """Суммы держатся до первой новой пары: часов пар нет (мир сна не пережил), и она их забывает целиком."""
        self._form = {k: [np.asarray(f[0], dtype=float), np.asarray(f[1], dtype=float), None] for k, f in d["form"].items()}
        g = d["dof"]
        self._dof = None if g is None else [tuple(g[0]), np.asarray(g[1], dtype=float), np.asarray(g[2], dtype=float), None]

    # ── вид под взглядом ──
    def _what(self, sight, loci) -> "np.ndarray | None":
        """Вид у мест `loci` ((k, 2), рад, система головы): энергия ориентаций мелких клеток в фовее от места по телесному
        углу ⊕ цвет — не зависит от места на сетчатке. → (k, ориентации + 2); None — мелких клеток нет."""
        import torch
        from vision.eye import cell_dirs, default_eye, parvo_eye
        if sight.fine is None:
            return None
        z = sight.fine.z
        dev = z.device
        geo = self._geo
        if geo is None or geo[0] is not dev:
            pe = parvo_eye()
            ecc = np.asarray(pe.ecc_of(), dtype=float)
            al = np.asarray(pe._alpha, dtype=float)
            area = (ecc * np.diff(np.asarray(pe._ang[1], dtype=float)) * (TWO_PI / al.size))[:, None] * np.ones((1, al.size))
            cx, cy = cell_dirs(ecc, al)
            geo = self._geo = (dev, *(torch.as_tensor(a.ravel(), device=dev, dtype=torch.float32) for a in (cx, cy, area)))
        _d, cx, cy, area = geo
        L = torch.as_tensor(np.asarray(loci, dtype=float).reshape(-1, 2), device=dev, dtype=torch.float32)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        near = torch.hypot(cx[None] + g[0] - L[:, :1], cy[None] + g[1] - L[:, 1:]) <= float(default_eye().thf)
        w = area[None] * near                                                        # (k, клетки)
        e = w @ (z.abs() ** 2).reshape(-1, z.shape[2]).float()                       # (k, ориентации)
        tot = torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
        h = sight.fine.hue
        col = (torch.zeros((L.shape[0], 2), device=dev) if h is None else
               torch.stack([w @ h.real.reshape(-1).float(), w @ h.imag.reshape(-1).float()], dim=1) / tot)
        return np.concatenate([_unit(e.double().cpu().numpy()), col.double().cpu().numpy()], axis=1)

    # ── миг ──
    def moment(self, m, law: "dict | None", dt: float) -> None:
        """Миг глаза по закону источника: `act` — толчки, `pull` — тяги, `blow` · `sweet` — исходы мира. Пара толчка — вид до
        (прошлый миг, то же место) → вид после ⊕ исходы. Без звеньев органу жить нечем."""
        from vision.eye import default_eye
        if law is None or not ("act" in law or "pull" in law):
            self._now = None
            return
        sight = m["look"]["sight"]
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        quiet = bool(m["world"]["suppressed"])
        c = None if quiet else self._what(sight, [g])
        prev, self._now = self._now, (None if c is None else (c[0], g))
        blow = float(law["blow"]) if "blow" in law else 0.0
        sweet = float(law["sweet"]) if "sweet" in law else 0.0
        t = float(self.rt.vision.when)
        if ("act" in law and prev is not None and self._now is not None
                and np.hypot(g[0] - prev[1][0], g[1] - prev[1][1]) <= float(default_eye().thf)):
            x = np.concatenate([prev[0], [1.0]])
            y = np.concatenate([self._now[0], [blow, sweet]])
            for k, v in law["act"].items():
                if float(v) != 0.0:
                    f = self._form.setdefault(k, [np.zeros((x.size, x.size)), np.zeros((x.size, y.size)), None])
                    a = 0.0 if f[2] is None else _forget(f[2], t)
                    f[0], f[1], f[2] = a * f[0] + np.outer(x, x), a * f[1] + np.outer(x, y), t
        if "pull" in law and dt > 0.0:
            self._trying(law["pull"], sweet > 0.0, dt)
            if not quiet:
                self._feel(sight, law["pull"], blow > 0.0, dt, t)

    def _trying(self, pull: dict, arrived: bool, dt: float) -> None:
        """Пробы — гладкий ход на весь диапазон звена с самым долгим лагом тела; «не приезжаю» копится законом усталости
        (`_tire`), приезд гасит."""
        from body.reflexes import _tire
        names = tuple(sorted(pull))
        a = float(np.exp(-dt / float(LAGS[-1])))
        if self._try is None or self._try.size != len(names):
            self._try = np.zeros(len(names))
        self._try = a * self._try + np.sqrt(1.0 - a * a) * self._rng.standard_normal(len(names))
        self._unarrived = 0.0 if arrived else _tire(self._unarrived, 1.0, dt / float(self.rt.MOMENT_S))

    def dof(self) -> "tuple | None":
        """→ (звенья, G (2 × звенья): ход держимого, рад/с на единицу тяги) или None, пока направления не прожиты `MIN_LIVED`
        парами от `PULLED`."""
        d = self._dof
        if d is None or float(np.linalg.eigvalsh(d[1]).min()) < MIN_LIVED * PULLED * PULLED:
            return None
        return d[0], np.linalg.solve(d[1], d[2]).T

    def _seen_moving(self, sight, dt: float) -> tuple:
        """Два свидетеля хода, рад/с (реафферентация, фон Хольст): держимое (`slip`) и поле — средний ход клеток со сдвигом
        меньше σ кольца (однозначность несущей), чьё необъяснённое из ряда вон. → (держимое, поле, клетки (dx, dy, w, x, y)
        или None)."""
        fld = self.rt.vision.field()
        held = np.asarray(fld.slip, dtype=float) / dt
        mv = fld.moved(sight)
        if mv is None:
            return held, np.zeros(2), None
        dx, dy, w, cx, cy = mv
        w = w * (np.hypot(dx, dy) < np.asarray(fld._sig, dtype=float)[:, None])
        v = w[w > 0.0]
        if v.size == 0:
            return held, np.zeros(2), None
        w = np.where(w > out_of_ordinary(v), w, 0.0)
        tot = float(w.sum())
        if not tot > 0.0:
            return held, np.zeros(2), None
        return held, np.array([(dx * w).sum(), (dy * w).sum()]) / tot / dt, (dx, dy, w, cx, cy)

    def _feel(self, sight, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Мои тяги → ход того, что движется: степени свободы совместно — одна прямая МНК (удар пары не даёт). Мою вещь везёт
        копия команды, на место ставит свидетель, согласный с ожидаемым: держимое — у взгляда, поле — где его клетки."""
        held, side, cells = self._seen_moving(sight, dt)
        nh, ns = float(np.hypot(*held)), float(np.hypot(*side))
        f = (nh * held + ns * side) / (nh + ns) if nh + ns > 0.0 else held       # говорит тот, кто видит ход
        names = tuple(sorted(pull))
        x = np.array([float(pull[k]) for k in names])
        if self._dof is None or self._dof[0] != names:
            self._dof = [names, np.zeros((len(names), len(names))), np.zeros((len(names), f.size)), None]
        d = self._dof
        if not pain:
            k = 0.0 if d[3] is None else _forget(d[3], t)
            d[1], d[2], d[3] = k * d[1] + np.outer(x, x), k * d[2] + np.outer(x, f), t
        lived = self.dof()
        if lived is None:
            return
        e = lived[1] @ x                                                         # ожидаемый ход моей вещи
        if self.where is not None:
            self.where = (self.where[0] + float(e[0]) * dt, self.where[1] + float(e[1]) * dt)
        e2 = float(e @ e)
        if not e2 > 0.0:
            return
        if float(held @ e) > HALF_SATURATED * e2:
            self.where = (float(sight.gaze[0]), float(sight.gaze[1]))           # держимое движется как моё — оно моё
        elif cells is not None:
            dx, dy, w, cx, cy = cells
            agree = np.clip(dx * e[0] + dy * e[1], 0.0, None) * w * (dx * e[0] + dy * e[1] > HALF_SATURATED * e2 * dt)
            a = float(agree.sum())
            if a > 0.0:
                self.where = (float((agree * cx).sum() / a), float((agree * cy).sum() / a))

    # ── две волны ──
    def _drive(self, C: np.ndarray, link: str) -> np.ndarray:
        """Тяга толчка у видов `C` (k, D): цель (вид через прожитое отображение) против продолжения (сам вид) — доля вида,
        которую толчок изменит, − удар + сладкое, 0…1; непрожитое звено ждёт пустоты — 1."""
        D = C.shape[1]
        f = self._form[link] if link in self._form else None
        T = (np.zeros((C.shape[0], D + 2)) if f is None else
             np.concatenate([C, np.ones((C.shape[0], 1))], axis=1) @ np.linalg.lstsq(f[0], f[1], rcond=None)[0])
        n = np.abs(C).sum(axis=1)
        share = np.where(n > 1e-12, np.abs(T[:, :D] - C).sum(axis=1) / np.maximum(n, 1e-12), 0.0)
        return np.clip(share - T[:, D] + T[:, D + 1], 0.0, 1.0)

    def pulls(self, links) -> dict:
        """→ {звено: тяга}. Тяга — обратная прямая степеней свободы на промах моего до взгляда за миг ⊕ пробы в мере
        усталости «не приезжаю» (не прожито или моего не видел — одни пробы). Толчок — у вида под взглядом; глаз прыгнул — 0."""
        from body.reflexes import _tiredness
        g = self.rt.gaze.eye
        lived = self.dof()
        p, names = None, ()
        if self._dof is not None and self._try is not None:
            names = self._dof[0]
            p = _tiredness(self._unarrived) * self._try
            if lived is not None and self.where is not None and g is not None:
                want = np.array([float(g[0]) - self.where[0], float(g[1]) - self.where[1]]) / float(self.rt.MOMENT_S)
                p = p + np.linalg.lstsq(lived[1], want, rcond=None)[0]
            p = np.clip(p, -1.0, 1.0)
        out = {}
        for k in links:
            if k in names:
                out[k] = float(p[names.index(k)])
            else:
                out[k] = 0.0 if self._now is None else float(self._drive(self._now[0][None], k)[0])
        return out

    def wanted(self, sight) -> "np.ndarray | None":
        """Внимание ради акта → целевая волна на карте взгляда (кольца × спицы), 0…1: что сделал бы толчок, смотри я туда;
        держит взгляд на цели, пока волны не сойдутся (Neggers & Bekkering 2000). None — толчков не было или вида нет."""
        if not self._form or self._now is None:
            return None
        from vision.eye import cell_dirs
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        C = self._what(sight, np.stack([cx.ravel(), cy.ravel()], axis=1))
        if C is None:
            return None
        best = np.max([self._drive(C, k) for k in self._form], axis=0)
        return best.reshape(cx.shape) * np.asarray(sight.seen, dtype=float)
