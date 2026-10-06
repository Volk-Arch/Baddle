"""Взгляд: фиксация (`hold`), прошлый взгляд (`eye`), метки осмотра (`marks`); сверху — место ПРЕДСКАЗЫВАЕТ раскладку
(`want_cells`), вещь ЦЕЛИТ (`bias_field`), идущее тело тянет к пути (`_going`), просветы зовут (`_openings`). Руки взгляда
не читают: курс берёт поле."""
from __future__ import annotations


class Gaze:
    """Состояние взгляда и ожидание мига."""

    def __init__(self, rt):
        from vision.colliculus import Marks
        self.rt = rt
        # фиксация — процесс (`colliculus.gaze_process`): build — накопленное · held_s — с мира · dir — рад · well — яма ·
        #   extent — рад · view — вид вещи слову вслед (`name_attended`) · jump — прыжок на следующий миг (дальше фовеи —
        #   саккада) · taken — сколько вида поле взяло · name · conf — осмотр (`_read_dug`)
        self.hold: dict = {"build": None, "held_s": 0.0, "dir": None, "well": None, "extent": 0.0, "view": None,
                           "jump": 0.0, "taken": 0.0, "name": None, "conf": 0.0}
        self.eye = None                  # рад, система головы; None — ещё не смотрел
        self.marks = Marks()

    def _expectation(self) -> dict:
        """→ {ahead, want — раскладка ожидаемого места, held — держимое ядром с весом}; раз на миг, под замком ядра."""
        with self.rt._core:
            ahead = self.what_is_ahead()
            place = self.rt.place
            w = place._place_index(ahead["view"])
            want = place._places_core().mean(w) if w is not None else None
            bc = self.rt.substrate.belief_core
            held = []
            for k, w in sorted(bc.window() if bc is not None else [], key=lambda t: -t[1]):
                # слово в уме ведёт взгляд к своей живой вещи; без неё — просто слово
                t = (self.rt.thing.thing_of_name(self.rt.thing.name_of_word(k))
                     if str(k).startswith(("слово:", "имя:")) else None)
                held.append((f"вещь:t{t}" if t is not None else k, float(w)))
            return {"ahead": ahead, "want": want, "held": held}

    def want_cells(self, hv, ex) -> "np.ndarray | None":
        """Расхождение раскладки (`hv`: внешняя треть колец карты головы, громкость мод единичным вектором) с ожидаемым
        местом (`ex`), назад на клетки взгляда: там мир меняется в место; в ландшафт — слагаемым. None — ничего не ждётся."""
        import numpy as np
        from vision.eye import _BAND_EDGES
        if float(ex["ahead"]["confidence"]) <= 0.0 or ex["want"] is None:
            return None
        want = ex["want"]
        lo = _BAND_EDGES[2]
        a = hv.amp[lo:].ravel()
        w = np.asarray(want, dtype=float).ravel()[:a.size]
        na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
        if not (na > 1e-9 and nw > 1e-9 and w.size == a.size):
            return None
        mem = np.zeros(hv.amp.shape[:2])
        mem[lo:] = (na * np.abs(a / na - w / nw)).reshape(hv.amp[lo:].shape).sum(axis=2)
        return np.where(hv.back >= 0, mem.reshape(-1)[np.maximum(hv.back, 0)], 0.0)

    def _gaze_bias(self, ex: "dict | None" = None) -> list:
        """Тяги сверху — цели вещей: [(x, y рад, сила), …]."""
        ex = ex if ex is not None else self._expectation()
        return self._held_gaze(ex)               # thought or own object attention

    def way(self) -> "tuple | None":
        """Идёт ли тело или собралось (газ жмёт); без отолитов тела нет — тем же законом, что у руля. → (темп, шея рад) или
        None."""
        from body.reflexes import STILL
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or "g_lat" not in vs._depth_law:
            return None
        # темп = ход / (ход + `STILL`): на пороге «стоит» — половина, дальше насыщается
        flow = float(self.rt.wheel._travel())
        pace = flow / (flow + STILL) if flow > 0.0 else 0.0
        go = max(pace, max(0.0, float(self.rt.wheel._motor_throttle)))
        if not go > 0.0:
            return None
        return float(go), float(self.rt.vision._neck_now)

    def _going(self) -> "tuple | None":
        """Идущее тело смотрит в фокус расширения (Gibson 1950; Ebrahimpour и др. 2016), отведённый к открытому пути
        (`world["way"]`), на высоте покоя глаза — путь её не вычисляет: опережает руки. → (x, y рад, сила = темп) или None;
        в ландшафт — слагаемым, не множителем."""
        from math import pi

        from body.self_motion import at_rest
        w = self.way()
        if w is None:
            return None
        go, neck = w
        iw = self.rt.vision.world
        way = iw["way"] if iw is not None else None
        # голова назад — путь позади тела
        travel = pi if self.rt.vision._back else 0.0
        x, y = at_rest(travel + (0.0 if way is None else float(way)), neck)
        return (float(x), float(y), float(go))

    def _openings(self) -> list:
        """Невыбранные просветы (`world["ways"]`) зовут взгляд на высоте покоя глаза силой в доле выбранного; спад хода их не
        ослабляет. → [(x, y рад, доля), …]."""
        from math import pi

        from body.self_motion import at_rest
        vs, iw = self.rt._video_stream, self.rt.vision.world
        if vs is None or vs._depth_law is None or iw is None:
            return []
        neck = float(self.rt.vision._neck_now)
        travel = pi if self.rt.vision._back else 0.0
        return [(*at_rest(travel + float(a), neck), float(s)) for a, s in iw["ways"]]

    def _held_gaze(self, ex: "dict | None" = None) -> list:
        """Вещь целит глаз туда, где её объектный файл стоит сейчас (живой: `trace` > ½): держимая мыслью — силой удержания;
        живой файл без взгляда — силой своей жизни, доязыково (Kahneman & Treisman 1992; Pylyshyn 1989). Тянут все, как
        популяция; место не тянет."""
        import numpy as _np

        from house.laws import HALF_SATURATED
        ex = ex if ex is not None else self._expectation()
        pulls, thought = [], set()
        t = self.rt.thing._things
        if t is None or t.where.shape[0] == 0:
            return pulls
        for k, _wgt in ex["held"]:
            ks = str(k)
            if not ks.startswith("вещь:t") or not ks[len("вещь:t"):].isdigit():
                continue
            w = int(ks[len("вещь:t"):])
            if w >= t.where.shape[0] or t.trace[w] <= HALF_SATURATED or not _np.all(_np.isfinite(t.where[w])):
                continue
            pulls.append((float(t.where[w, 0]), float(t.where[w, 1]), float(min(1.0, max(0.0, _wgt)))))
            thought.add(w)
        # глаз сам: живые файлы, кроме стоящего под взглядом
        att = self.rt.gaze.hold["well"]
        alive = (t.trace > HALF_SATURATED) & _np.isfinite(t.where).all(axis=1)
        if att is not None and 0 <= int(att) < alive.size:
            alive[int(att)] = False
        for w in _np.flatnonzero(alive):
            if int(w) not in thought:
                pulls.append((float(t.where[w, 0]), float(t.where[w, 1]), float(t.trace[w])))
        return pulls

    def what_is_ahead(self) -> dict:
        """Шаг ядра «что за чем» (`step_from`, как у слов) от нынешнего места к сильнейшему месту → {view, confidence —
        проекция шага ≤ 1}."""
        _empty = {"view": None, "confidence": 0.0}
        bc = self.rt.substrate.belief_core
        place = self.rt.place
        cur = place._place_cur
        if bc is None or cur is None:
            return dict(_empty)
        key = f"место:p{cur}"
        xf = bc.phases(key)
        if xf is None:
            return dict(_empty)
        k, sc = bc.step_from(xf, key, kind="место:", adapt=False)
        if k is None:
            return dict(_empty)
        return {"view": k[len("место:"):], "confidence": round(float(min(1.0, sc)), 3)}
