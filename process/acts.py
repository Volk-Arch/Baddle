"""ДВЕ ВОЛНЫ — что делает мой акт (роадмап VII: 71 · 72; `docs/acts.ru.md`).

Поле само несёт ТЕКУЩУЮ волну: ожидание по умолчанию — продолжение (вид под взглядом остаётся тем, чем он есть; моя вещь — там,
где была). АКТ — вторая, ЦЕЛЕВАЯ волна: продолжение, пересчитанное прожитым ответом звена. Звено тянет в меру того, насколько цель
отличается от продолжения; где они совпали — приезд, резонанс, звено у базы. Знакомость отдельно не нужна: непрожитое звено ждёт
пустоты, а пустота отличается от всего — тянет целиком (вопрос «к чему?»). Учит только ответ мира: пара «до → что мир дал»
(Held & Hein: своя тяга; удар пары движению не даёт).

Звенья двух родов — их называет закон источника. ТОЛЧОК (`act`) меняет вид под взглядом: прожитое отображение «вид ⊕ 1 → вид после
⊕ удар ⊕ сладкое» (бегущие суммы наименьших квадратов, с памятью мышцы) — его целевая волна; тяга толчка — доля вида, которую он
изменит, без удара и со сладким сверху; она же зовёт глаз туда, где она есть, и держит его там, пока волны не сойдутся (взгляд
стоит на цели, пока рука не пришла — Neggers & Bekkering 2000). ТЯГА (`pull`) движет МОЁ. СТЕПЕНИ СВОБОДЫ проживаются СОВМЕСТНО:
ход того, что движется, против всех моих тяг разом — одна прямая наименьших квадратов с памятью мышцы: какое звено что двигает и
насколько, даже когда тяги идут вместе. Свидетелей хода два (реафферентация уровня вещи, фон Хольст): ФОВЕЯ — куда сдвинулся
кусок, который держит глаз (`InnerEye.slip`), и ПОЛЕ — ход клеток, чьё необъяснённое из ряда вон (`InnerEye.moved`), каждая в
однозначности своей несущей (сдвиг за шаг меньше σ её кольца — тот же закон, каким поле читает поворот; дальше фаза
заворачивается); говорит тот, кто видит ход (одномерные мышцы по ходу всех клеток проживали 3%
хода вещи под удержанным глазом, и в замкнутой петле — ложные перекрёстные ответы). Где моя вещь — её везёт копия моей команды
(она идёт туда, куда я её тяну), а ставит на место тот свидетель, чей ход согласен с ожидаемым от моих тяг: держимое — у
взгляда, периферия — там, где её клетки движутся как моё. Тяги ведут моё туда, куда смотрит глаз: нужный ход — промах за миг, тяга —
обратная прожитая прямая. ЗВЕНО ПРОБУЕТ САМО (Игорь 10-03: «поле всегда куда-то идёт и приходит»): свой ход звена — весь его
диапазон с самым долгим лагом тела — в мере того, как устало «не приезжаю» (закон усталости мысли): приезд (сладкое мира) гасит
пробы, долгий неприезд их возвращает.
"""
from __future__ import annotations

import numpy as np

from core.belief_core import TWO_PI
from core.suppression_posterior import HALF_SATURATED
from process.cerebellum import LAGS, MIN_LIVED, PULLED, _forget


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    m = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(m > 1e-12, v / np.maximum(m, 1e-12), v)


class Acts:
    """Целевые волны звеньев против продолжения. Своего в ядре мысли ничего: прожитое — отображения толчков и мышцы тяг."""

    def __init__(self, rt):
        self.rt = rt
        self._form: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, часы последней пары]: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое
        self._dof = None                 # степени свободы: [звенья тяг, Σ x·xᵀ, Σ x·fᵀ, часы] — мои тяги → ход держимого
        self._pull: dict = {}            # тяга → последняя применённая
        self.where = None                # где моя вещь (x, y рад, система головы); None — не видел, чтобы она шла от тяги
        self._try = None                 # свой ход звеньев тяг (на звено, в доле диапазона) — пробы
        self._unarrived = 0.0            # «не приезжаю» — накопленное присутствие, мигов (закон усталости мысли)
        self._rng = np.random.default_rng(0)
        self._now = None                 # (вид под взглядом, взгляд) этого мига; None — глаз прыгнул
        self._geo = None                 # углы мелких клеток и их телесный угол — на устройстве взгляда

    # ── переживает сон: что звенья делают, прожито — процедурная память, как нормы мозжечка ──
    def to_dict(self) -> dict:
        return {"form": {k: [f[0].tolist(), f[1].tolist()] for k, f in self._form.items()},
                "dof": None if self._dof is None else [list(self._dof[0]), self._dof[1].tolist(), self._dof[2].tolist()]}

    def from_dict(self, d: dict) -> None:
        """Часы пар — мира, который сна не пережил: суммы держатся, а забывать их начнёт новая первая пара."""
        self._form = {k: [np.asarray(f[0], dtype=float), np.asarray(f[1], dtype=float), None] for k, f in d["form"].items()}
        g = d["dof"]
        self._dof = None if g is None else [tuple(g[0]), np.asarray(g[1], dtype=float), np.asarray(g[2], dtype=float), None]

    # ── вид под взглядом ──
    def _what(self, sight, loci) -> "np.ndarray | None":
        """ЧТО у мест `loci` ((k, 2), рад в системе головы): мелкие клетки взгляда в пределах фовеи от места, собранные — энергия
        по ориентациям в меру телесного угла клетки ⊕ цвет: вид не зависит от того, где на сетчатке его читать. → (k, ориентации + 2)
        или None (мелких клеток нет)."""
        import torch
        from adapters.eye import cell_dirs, default_eye, parvo_eye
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
        """Миг глаза по его снимку `m` и закону источника этого кадра: `act` — толчки звеньев, что мир применил ({звено: значение},
        покой — ноль), `pull` — тяги звеньев, `blow` · `sweet` — исходы мира. Пара толчка — тем же мигом, что несёт закон акта, у
        того же места: вид до (прошлый миг) → вид после ⊕ исходы. У источника без звеньев органу жить нечем."""
        from adapters.eye import default_eye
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
        """Свой ход звеньев тяг за миг: гладкий, весь диапазон звена с самым долгим лагом тела, и «не приезжаю» — присутствие
        акта, которое приезд гасит (`process.wheel._tire`)."""
        from process.wheel import _tire
        names = tuple(sorted(pull))
        a = float(np.exp(-dt / float(LAGS[-1])))
        if self._try is None or self._try.size != len(names):
            self._try = np.zeros(len(names))
        self._try = a * self._try + np.sqrt(1.0 - a * a) * self._rng.standard_normal(len(names))
        self._unarrived = 0.0 if arrived else _tire(self._unarrived, 1.0, dt / float(self.rt.MOMENT_S))

    def dof(self) -> "tuple | None":
        """Прожитые степени свободы: (звенья тяг, G (2 × звенья) — ход держимого, рад/с, на единицу тяги) или None, пока каждое
        направление тяг не прожито `MIN_LIVED` парами, тянувшими не меньше `PULLED`."""
        d = self._dof
        if d is None or float(np.linalg.eigvalsh(d[1]).min()) < MIN_LIVED * PULLED * PULLED:
            return None
        return d[0], np.linalg.solve(d[1], d[2]).T

    def _seen_moving(self, sight, dt: float) -> tuple:
        """Два свидетеля хода за шаг, рад/с: держимое (`slip`) и поле — средний ход клеток в однозначности их несущей, чьё
        необъяснённое из ряда вон всех клеток шага (медиана ⊕ два робастных разброса: прочие поле объяснило) → (держимое (2,),
        поле (2,), его клетки (dx, dy, вес, x, y) или None)."""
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
        med = float(np.median(v))
        w = np.where(w > med + 2.0 * 1.4826 * float(np.median(np.abs(v - med))), w, 0.0)
        tot = float(w.sum())
        if not tot > 0.0:
            return held, np.zeros(2), None
        return held, np.array([(dx * w).sum(), (dy * w).sum()]) / tot / dt, (dx, dy, w, cx, cy)

    def _feel(self, sight, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Мои тяги → ход того, что движется: пара степеням свободы (удар пары не даёт); где моя вещь — копией команды, и ставит
        её на место свидетель, чей ход согласен с ожидаемым от моих тяг."""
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
        for i, kk in enumerate(names):
            self._pull[kk] = float(x[i])
        lived = self.dof()
        if lived is None:
            return
        e = lived[1] @ x                                                         # ход моей вещи, которого ждут мои тяги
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
        """Тяга толчка у видов `C` (k, D): цель (продолжение, пересчитанное прожитым отображением звена) против продолжения (сам
        вид) — доля вида, которую толчок изменит, мерой самого вида; без удара, со сладким сверху. Непрожитое звено ждёт пустоты —
        доля 1: вопрос."""
        D = C.shape[1]
        f = self._form[link] if link in self._form else None
        T = (np.zeros((C.shape[0], D + 2)) if f is None else
             np.concatenate([C, np.ones((C.shape[0], 1))], axis=1) @ np.linalg.lstsq(f[0], f[1], rcond=None)[0])
        n = np.abs(C).sum(axis=1)
        share = np.where(n > 1e-12, np.abs(T[:, :D] - C).sum(axis=1) / np.maximum(n, 1e-12), 0.0)
        return np.clip(share - T[:, D] + T[:, D + 1], 0.0, 1.0)

    def pulls(self, links) -> dict:
        """Тяги звеньев `links` этим мигом → {звено: тяга}. Тяга ведёт моё туда, куда смотрит глаз, обратной прожитой прямой
        степеней свободы (у взгляда промах сходит на нет сам: приезд) ⊕ свой ход звена в мере усталости «не приезжаю»: пока
        степени свободы не прожиты или моего не видел — одни пробы. Толчок — своей тягой у вида под взглядом (глаз прыгнул — места
        акта нет, ноль); тянул ли звено ход (`PULLED`) — у звена и мира."""
        from process.wheel import _tiredness
        g = self.rt._video_stream._eye if self.rt._video_stream is not None else None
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
        """ВНИМАНИЕ РАДИ АКТА — целевая волна на карте взгляда (кольца × спицы), 0…1: что сделал бы мой толчок, смотри я туда (вид
        у клетки через прожитое отображение), — и там, куда глаз смотрит: акт держит взгляд на своей цели, пока волны не сойдутся.
        None — толчков не было или места взгляда нет."""
        if not self._form or self._now is None:
            return None
        from adapters.eye import cell_dirs
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        C = self._what(sight, np.stack([cx.ravel(), cy.ravel()], axis=1))
        if C is None:
            return None
        best = np.max([self._drive(C, k) for k in self._form], axis=0)
        return best.reshape(cx.shape) * np.asarray(sight.seen, dtype=float)
