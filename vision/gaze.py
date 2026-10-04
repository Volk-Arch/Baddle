"""Взгляд: его состояние — фиксация (`hold`), куда глаз смотрел прошлым мигом (`eye`), метки осмотра (`marks`), — и взгляд
сверху: что впереди, что в уме, и куда от этого идёт фовея.

Ожидание мига орган читает у ядра, места и вещи. Место впереди отдаёт ПРЕДСКАЗАНИЕ — ожидаемую раскладку, которая входит в ландшафт взгляда
остатком против памяти (`want_cells` → `saccade.saccade_field`); вещь отдаёт ЦЕЛЬ — тягу (x, y, сила) для
`saccade.bias_field`; идущее тело целит взгляд ТУДА, КУДА ИДЁТ (`_going`), прочие просветы поля путей зовут его тоже
(`_openings`). Руки взгляда не читают: курс берёт поле.
"""
from __future__ import annotations


class Gaze:
    """Состояние взгляда и ожидание мига: место предсказывает взгляду, вещь целит его."""

    def __init__(self, rt):
        from vision.colliculus import Marks
        self.rt = rt
        # фиксация — процесс (`colliculus.gaze_process`): накопленное побуждение · сколько секунд мира держится фиксация ·
        #   направление · яма под взглядом · протяжённость найденного · вид вещи под взглядом (им слово, сказанное вслед
        #   взгляду, называет её — `ThingFloor.name_attended`) · прыжок глаза, намеченный на следующий миг (дальше фовеи —
        #   саккада: магно молчит, `Stream._gaze_now`) · сколько вида фиксации поле уже взяло (время на месте — физика поля)
        self.hold: dict = {"build": None, "held_s": 0.0, "dir": None, "well": None, "extent": 0.0, "view": None,
                           "jump": 0.0, "taken": 0.0}
        self.eye = None                  # куда глаз смотрел прошлым мигом, рад в системе головы (None — ещё не смотрел)
        self.marks = Marks()             # метки осмотра — память актов взгляда

    def _expectation(self) -> dict:
        """Что впереди и что в уме — {ahead: `what_is_ahead`, want: раскладка ожидаемого места (им целит глаз), held: вещи и
        места, которые держит ядро, с весом удержания (им целит мысль)} — одно чтение ядра на миг, под замком ядра: его
        пишут миг мысли и речь из своих потоков (узнавание — в такте глаза, подряд)."""
        with self.rt._core:
            ahead = self.what_is_ahead()
            place = self.rt.place
            w = place._place_index(ahead["view"])
            want = place._places_core().mean(w) if w is not None else None
            bc = self.rt.substrate.belief_core
            held = []
            for k, w in sorted(bc.window() if bc is not None else [], key=lambda t: -t[1]):
                # слово в уме ведёт взгляд к своей вещи: волна слова → имя (`name_of_word` — членом мира или основой звука) →
                #   живой файл с ребром в это имя (`thing_of_name`: «дому» — к файлу дома); слово без живой вещи — просто слово
                t = (self.rt.thing.thing_of_name(self.rt.thing.name_of_word(k))
                     if str(k).startswith(("слово:", "имя:")) else None)
                held.append((f"вещь:t{t}" if t is not None else k, float(w)))
            return {"ahead": ahead, "want": want, "held": held}

    def want_cells(self, hv, ex) -> "np.ndarray | None":
        """Ожидание места против нынешней раскладки — на карте головы (`hv`, внешняя треть её колец: громкость мод единичным
        вектором, как у раскладки места), назад на клетки взгляда, каждой — её клетки головы. Ожидаемая раскладка — средний
        вид места, куда ведёт ребро от нынешнего (`ex` — ожидание мига, `what_is_ahead`); входит в ландшафт взгляда
        ПРЕДСКАЗАНИЕМ (слагаемым, `saccade.saccade_field`): где раскладка расходится с ожидаемой, там мир меняется в место.
        None — впереди ничего не ждётся."""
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
        """Тяги взгляда сверху — цели, не предсказание: [(x, y рад в системе головы, сила), …] (пусто — никто не тянет);
        прикладывает их `saccade.bias_field` пятнами карты. Целят вещи (`_held_gaze`: держимые мыслью и живые своими файлами).
        Заметность умножается сверху, и громкая неожиданность берёт своё."""
        ex = ex if ex is not None else self._expectation()
        return self._held_gaze(ex)               # the thought or the eye's own object attention

    def way(self) -> "tuple | None":
        """ИДЁТ ЛИ ТЕЛО — темп идущего и где голова стоит на теле: идёт тело — или собралось идти (нога уже жмёт газ: трогаясь,
        человек смотрит туда, куда поедет, ДО того как тронется). Источник без отолитов (стол, доска) тела, которое идёт, не
        имеет — тем же законом его не живёт и руль (`Wheel.live_frame`): движущаяся по столу вещь даёт полю поток, но не ход.
        → (темп, шея рад) или None — тело не едет."""
        from body.reflexes import STILL
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or "g_lat" not in vs._depth_law:
            return None
        # темп идущего — ход тела в мере его «стоит» (`STILL`): вдвое быстрее стоящего — половина, дальше насыщается
        flow = float(self.rt.wheel._travel())
        pace = flow / (flow + STILL) if flow > 0.0 else 0.0
        go = max(pace, max(0.0, float(self.rt.wheel._motor_throttle)))
        if not go > 0.0:
            return None
        return float(go), float(self.rt.vision._neck_now)   # где голова стоит на теле на кадре глаза — проприоцепция шеи

    def _going(self) -> "tuple | None":
        """Идущее тело смотрит туда, куда идёт, — в ФОКУС РАСШИРЕНИЯ, откуда течёт мир (Gibson 1950; у человека точка схода
        сама тянет взгляд — Ebrahimpour и др. 2016), отведённый туда, куда открыт путь (`world["way"]` — направление, которое
        просят и руки): глаз читает дальнюю часть того же пути и потому опережает руки. Направление — от оси тела в систему
        головы тем же законом, что фокус расширения поля (`body.on_head`); высота цели — ПОКОЙ ГЛАЗА (`EYE_REST_DEG`: пару
        градусов ниже прямого — расслабленный глаз), путь её не вычисляет; мир глаз держит стабилизацией (VOR ⊕
        проскальзывание, что читает поле). → (направление x, y в системе
        головы, рад; сила = темп тела): стоящее смотрит куда хочет, на ходу взгляд стянут к пути. Цель входит в ландшафт
        СЛАГАЕМЫМ своей клетки, не множителем: гладкая дорога объяснена и пуста, и множить на ней нечего."""
        from math import pi

        from body.self_motion import at_rest
        w = self.way()
        if w is None:
            return None
        go, neck = w
        iw = self.rt.vision.world
        way = iw["way"] if iw is not None else None
        # путь — в системе хода: голова смотрит назад — тело идёт туда, и путь лежит позади тела
        travel = pi if self.rt.vision._back else 0.0
        x, y = at_rest(travel + (0.0 if way is None else float(way)), neck)
        return (float(x), float(y), float(go))

    def _openings(self) -> list:
        """ПРОЧИЕ ПРОСВЕТЫ ЗОВУТ ВЗГЛЯД (К ОТКРЫТОМУ — две популяции одной карты: курс берёт выбранный просвет, взгляд зовут все):
        дальняя открытая точка каждого невыбранного просвета поля путей (`world["ways"]`) — в систему головы на высоте покоя глаза,
        сила — опора просвета в доле выбранного. Тягу пути ослабляет спад хода, эту — нет: притормозил — посмотрел, куда ещё можно
        (Игорь 09-30). → [(x, y рад, доля), …]."""
        from math import pi

        from body.self_motion import at_rest
        vs, iw = self.rt._video_stream, self.rt.vision.world
        if vs is None or vs._depth_law is None or iw is None:
            return []
        neck = float(self.rt.vision._neck_now)
        travel = pi if self.rt.vision._back else 0.0
        return [(*at_rest(travel + float(a), neck), float(s)) for a, s in iw["ways"]]

    def _held_gaze(self, ex: "dict | None" = None) -> list:
        """Вещь целит глаз — двумя правами. Мысль: вещь, которую держит общее ядро, тянет фовею туда, где её объектный
        файл стоит сейчас (`ThingField.where`, перевезённое ходом мира), пока файл жив (мир на его месте объяснён
        больше половины, `trace`); сила тяги — вес удержания. Глаз сам: живой объектный файл, за которым взгляд не
        стоит, тянет его к себе силой своей жизни — объектное внимание, которое у зверя держит предмет через саккады в
        сторону и возвращает к нему (Kahneman & Treisman 1992, объектные файлы; Pylyshyn 1989, слежение за несколькими
        предметами до ~4), и оно доязыковое: имени вещи не нужно. Не к месту, где вещь видели когда-то: на новой сцене
        взгляд ушёл бы к прошлой вещи. МЕСТО, которое держит мысль (план по карте мест), тянет глаз туда, где его вход лежит от
        меня (`PlaceFloor.toward`): глаз заглядывает туда, куда ведёт маршрут, раньше, чем тело там (Lappi 2018; Lehtonen et al.
        2014); руки его не читают — путь берёт только то, что поле видит открытым. Тянут ВСЕ — каждая своей силой, как популяция."""
        import numpy as _np

        from house.laws import HALF_SATURATED
        from body.self_motion import at_rest
        ex = ex if ex is not None else self._expectation()
        pulls, thought = [], set()
        vs = self.rt._video_stream
        neck = float(self.rt.vision._neck_now)
        for k, _wgt in ex["held"]:
            ks = str(k)
            if ks.startswith("место:p") and ks[len("место:p"):].isdigit():
                az = self.rt.place.toward(int(ks[len("место:p"):]))
                if az is not None:
                    pulls.append((*at_rest(az, neck), float(min(1.0, max(0.0, _wgt)))))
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
        # глаз сам: живые файлы, на которых взгляд сейчас не стоит (стоящий держит процесс взгляда), — каждый силой своей жизни
        att = self.rt.gaze.hold["well"]
        alive = (t.trace > HALF_SATURATED) & _np.isfinite(t.where).all(axis=1)
        if att is not None and 0 <= int(att) < alive.size:
            alive[int(att)] = False
        for w in _np.flatnonzero(alive):
            if int(w) not in thought:
                pulls.append((float(t.where[w, 0]), float(t.where[w, 1]), float(t.trace[w])))
        return pulls

    def what_is_ahead(self) -> dict:
        """Что впереди — читается общим ядром: от узла нынешнего места шаг по `W_asym` к сильнейшему узлу места;
        уверенность — сила ребра (≤ 1). Наружу: место (яма) и уверенность."""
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
        # то же чтение «что за чем», что у слов (`step_from`: деление хаба, усталость узла)
        k, sc = bc.step_from(xf, key, kind="место:", adapt=False)
        if k is None:
            return dict(_empty)
        return {"view": k[len("место:"):], "confidence": round(float(min(1.0, sc)), 3)}
