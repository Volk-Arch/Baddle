"""РУКА — ЧТО Я ДВИГАЮ, ИДЁТ ТУДА, КУДА СМОТРЮ (роадмап VII 72): быстрая дуга звеньев, которых тело не знает.

Звено источника (закон `pull` — какую тягу звена мир применил за кадр) тянет; глаз видит, что сдвинулось само: остаток стоячего поля — поле
предсказывает вид своим движением, и сдвиг, которого оно не ждало, есть ход вещи в мире (`InnerEye.moved`). Чем мир отвечает на
тягу звена, проживает МЫШЦА (`Muscle`, Held & Hein: только своя тяга, удар пары не даёт) — по оси на мышцу: тяга звена →
ход того, что движется. Вещь, что движется, как велит моя тяга, — МОЯ: её место — там, где ход клеток согласен с ходом, который
мои мышцы ждут от моих тяг. Звено тянет вещь туда, куда смотрит глаз: нужный ход — промах вещи до взгляда за миг, тяга —
обратная прямая мышцы; вещь у взгляда (в фовее) — ПРИЕЗД, резонанс: звено отпущено к базе. Пока мышца ответа не прожила, звено
тянуть не умеет — тянет то, что ему дают (лепет зовущего).
"""
from __future__ import annotations

import numpy as np

from process.muscle import Muscle


class Hand:
    """Мышцы звеньев источника (по две на звено: ход вещи по x и по y) ⊕ место своей вещи."""

    def __init__(self, rt):
        self.rt = rt
        self._mus: dict = {}             # звено → (мышца хода по x, мышца хода по y)
        self._pull: dict = {}            # звено → последняя применённая тяга
        self.where = None                # где моя вещь (x, y рад, система головы); None — не видел, чтобы она шла от тяги
        self._locus = None               # куда тянется рука — место взгляда, на котором начат акт «дотянуться»

    def moment(self, m, law: "dict | None", dt: float) -> None:
        """Шаг мира: какие тяги звеньев мир применил (`pull`), что сдвинулось само (`InnerEye.moved`) — пары мышцам; место моей вещи —
        где ход клеток согласен с ожидаемым от моих тяг."""
        if law is None or "pull" not in law or dt <= 0.0 or bool(m["world"]["suppressed"]):
            return
        fld = self.rt.vision.field()
        mv = fld.moved(m["look"]["sight"])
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
        t = float(self.rt.vision.when)
        pain = "blow" in law and float(law["blow"]) > 0.0
        act = law["pull"]
        for k in set(act) | set(self._mus):
            x = float(act[k]) if k in act else 0.0
            mx, my = self._mus.setdefault(k, (Muscle(2), Muscle(2)))
            mx.feel(x, fx, t, pain)
            my.feel(x, fy, t, pain)
            self._pull[k] = x
        # ДОТЯНУТЬСЯ — акт тела: глаз сел на новое место, и рука тянет туда свою вещь; что из этого вышло, проживает орган деяний
        #   (`Acts.begin`): там и решится, куда смотреть, чтобы дотянуться было сладко
        g = (float(m["look"]["sight"].gaze[0]), float(m["look"]["sight"].gaze[1]))
        from adapters.eye import default_eye
        if self.where is not None and (self._locus is None or np.hypot(g[0] - self._locus[0], g[1] - self._locus[1])
                                       > float(default_eye().thf)):
            self._locus = g
            self.rt.acts.begin({"reach": 1.0})
        # МОЯ ВЕЩЬ — где ход клеток согласен с ходом, которого мышцы ждут от моих тяг
        ex = sum((self._mus[k][0].gain() or 0.0) * self._pull[k] for k in self._mus)
        ey = sum((self._mus[k][1].gain() or 0.0) * self._pull[k] for k in self._mus)
        if ex * ex + ey * ey > 0.0:
            agree = np.clip(dx * ex + dy * ey, 0.0, None) * w
            s = float(agree.sum())
            if s > 0.0:
                self.where = (float((agree * cx).sum() / s), float((agree * cy).sum() / s))

    def pulls(self, links) -> "dict | None":
        """Тяги звеньев `links`, чтобы моя вещь пришла туда, куда смотрит глаз: нужный ход — промах до взгляда за миг; у фовеи —
        приезд, звенья у базы. None — тянуть не умею (ответ звена не прожит или вещи своей не видел)."""
        g = self.rt._video_stream._eye if self.rt._video_stream is not None else None
        if self.where is None or g is None:
            return None
        ex, ey = float(g[0]) - self.where[0], float(g[1]) - self.where[1]
        # нужный ход — промах за миг; у взгляда он сходит на нет сам: приезд — резонанс, звенья у базы без порога
        want = (ex / float(self.rt.MOMENT_S), ey / float(self.rt.MOMENT_S))
        # каждое звено берёт ту часть нужного хода, что лежит вдоль его прожитого ответа (две мышцы — вектор звена)
        out = {}
        for k in links:
            if k not in self._mus:
                return None
            gx, gy = self._mus[k][0].gain(), self._mus[k][1].gain()
            if gx is None and gy is None:
                return None
            gv = np.array([gx or 0.0, gy or 0.0])
            n2 = float(gv @ gv)
            out[k] = float(np.clip((np.array(want) @ gv) / n2, -1.0, 1.0)) if n2 > 0.0 else 0.0
        return out
