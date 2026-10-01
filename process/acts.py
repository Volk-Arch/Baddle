"""ДВЕ ВОЛНЫ — что делает мой акт (роадмап VII: 71 · 72; `docs/acts.ru.md`).

Поле само несёт ТЕКУЩУЮ волну: ожидание по умолчанию — продолжение (вид под взглядом остаётся тем, чем он есть; моя вещь — там,
где была). АКТ — вторая, ЦЕЛЕВАЯ волна: продолжение, пересчитанное прожитым ответом звена. Звено тянет в меру того, насколько цель
отличается от продолжения; где они совпали — приезд, резонанс, звено у базы. Знакомость отдельно не нужна: непрожитое звено ждёт
пустоты, а пустота отличается от всего — тянет целиком (вопрос «к чему?»). Учит только ответ мира: пара «до → что мир дал»
(Held & Hein: своя тяга; удар пары движению не даёт).

Звенья двух родов — их называет закон источника. ТОЛЧОК (`act`) меняет вид под взглядом: прожитое отображение «вид ⊕ 1 → вид после
⊕ удар ⊕ сладкое» (бегущие суммы наименьших квадратов, с памятью мышцы) — его целевая волна; тяга толчка — доля вида, которую он
изменит, без удара и со сладким сверху; она же зовёт глаз туда, где она есть, и держит его там, пока волны не сойдутся (взгляд
стоит на цели, пока рука не пришла — Neggers & Bekkering 2000). ТЯГА (`pull`) движет МОЁ: по мышце на ось — тяга звена → ход
того, что сдвинулось само (`InnerEye.moved`, клетки, чьё необъяснённое из ряда вон всех клеток шага); моё — где ход клеток согласен с ходом, которого мышцы ждут от моих тяг, и тяги
ведут его туда, куда смотрит глаз: нужный ход — промах за миг, тяга — обратная прямая мышцы.
"""
from __future__ import annotations

import numpy as np

from core.belief_core import TWO_PI
from process.muscle import Muscle, _forget


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    m = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(m > 1e-12, v / np.maximum(m, 1e-12), v)


class Acts:
    """Целевые волны звеньев против продолжения. Своего в ядре мысли ничего: прожитое — отображения толчков и мышцы тяг."""

    def __init__(self, rt):
        self.rt = rt
        self._form: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, часы последней пары]: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое
        self._mus: dict = {}             # тяга → (мышца хода по x, мышца хода по y)
        self._pull: dict = {}            # тяга → последняя применённая
        self.where = None                # где моя вещь (x, y рад, система головы); None — не видел, чтобы она шла от тяги
        self._now = None                 # (вид под взглядом, взгляд) этого мига; None — глаз прыгнул
        self._geo = None                 # углы мелких клеток и их телесный угол — на устройстве взгляда

    # ── переживает сон: что звенья делают, прожито — процедурная память, как нормы мозжечка ──
    def to_dict(self) -> dict:
        return {"form": {k: [f[0].tolist(), f[1].tolist()] for k, f in self._form.items()},
                "mus": {k: [m[0].to_dict(), m[1].to_dict()] for k, m in self._mus.items()}}

    def from_dict(self, d: dict) -> None:
        """Часы пар — мира, который сна не пережил: суммы держатся, а забывать их начнёт новая первая пара."""
        self._form = {k: [np.asarray(f[0], dtype=float), np.asarray(f[1], dtype=float), None] for k, f in d["form"].items()}
        self._mus = {}
        for k, (a, b) in d["mus"].items():
            mx, my = Muscle.from_dict(a), Muscle.from_dict(b)
            for m in (mx, my):
                m._at = None
                m._cmd.clear()
            self._mus[k] = (mx, my)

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
        if law is None:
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
        if "pull" in law and dt > 0.0 and not quiet:
            self._feel(sight, law["pull"], blow > 0.0, dt, t)

    def _feel(self, sight, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Тяги звеньев → ход того, что сдвинулось само: пары мышцам; моё — где ход клеток согласен с ожидаемым от моих тяг."""
        mv = self.rt.vision.field().moved(sight)
        if mv is None:
            return
        dx, dy, w, cx, cy = mv
        # ЧТО ДВИЖЕТСЯ — клетки, чьё необъяснённое из ряда вон всех клеток этого шага (медиана ⊕ два робастных разброса):
        #   прочие поле объяснило, их ход — шум, и среднее по полю разбавило бы ход вещи её долей в поле
        v = w[w > 0.0]
        if v.size == 0:
            return
        med = float(np.median(v))
        w = np.where(w > med + 2.0 * 1.4826 * float(np.median(np.abs(v - med))), w, 0.0)
        tot = float(w.sum())
        if not tot > 0.0:
            return
        fx, fy = float((dx * w).sum() / tot) / dt, float((dy * w).sum() / tot) / dt   # ход того, что движется, рад/с
        for k in set(pull) | set(self._mus):
            x = float(pull[k]) if k in pull else 0.0
            mx, my = self._mus.setdefault(k, (Muscle(2), Muscle(2)))
            mx.feel(x, fx, t, pain)
            my.feel(x, fy, t, pain)
            self._pull[k] = x
        # МОЁ — где ход клеток согласен с ходом, которого мышцы ждут от моих тяг
        ex = sum((self._mus[k][0].gain() or 0.0) * self._pull[k] for k in self._mus)
        ey = sum((self._mus[k][1].gain() or 0.0) * self._pull[k] for k in self._mus)
        if ex * ex + ey * ey > 0.0:
            agree = np.clip(dx * ex + dy * ey, 0.0, None) * w
            s = float(agree.sum())
            if s > 0.0:
                self.where = (float((agree * cx).sum() / s), float((agree * cy).sum() / s))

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
        """Тяги звеньев `links` этим мигом → {звено: тяга | None}. Тяга (мышцы прожиты) ведёт моё туда, куда смотрит глаз — у взгляда
        промах сходит на нет сам: приезд; None — ответ звена не прожит или моего не видел. Толчок — своей тягой у вида под взглядом
        (глаз прыгнул — места акта нет, ноль); тянул ли звено ход (`PULLED`) — у звена и мира."""
        g = self.rt._video_stream._eye if self.rt._video_stream is not None else None
        out = {}
        for k in links:
            if k in self._mus:
                gv = np.array([self._mus[k][0].gain() or 0.0, self._mus[k][1].gain() or 0.0])
                n2 = float(gv @ gv)
                if self.where is None or g is None or not n2 > 0.0:
                    out[k] = None
                    continue
                want = np.array([float(g[0]) - self.where[0], float(g[1]) - self.where[1]]) / float(self.rt.MOMENT_S)
                out[k] = float(np.clip((want @ gv) / n2, -1.0, 1.0))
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
