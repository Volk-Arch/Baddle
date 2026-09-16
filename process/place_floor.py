"""Этаж места: ямы из раскладок периферии, файл места — путь в одометрии тела (`docs/eye.md` §8).

Орган держит своё — ямы, их файлы, одометрию с её неуверенностью, дрейф на единицу пути — и спрашивает у соседей две
вещи: разложение кадра (`Vision.eye_frame`) и единицу пути — высоту глаза источника (`Runtime._source_eye_h`).
"""
from __future__ import annotations

# Проекция гиппокампа, общая для обеих половин эпизода. Сколько структуры ~900-мерной раскладки она сохранит, решает
# розыгрыш случайной матрицы, и ширина этого не лечит; сид не подбирался — число любой пробы есть один розыгрыш.
_SCENE_UNITS = 256
_SCENE_SEED = 42
#: окно нормы шага места — в ВИДАХ: вид места роется на каждую высоту глаза пути, так что виды и есть путь тела
#: (120 видов ≈ 120 высот глаза); секунды тут ни при чём — стоя место видов не добавляет
_PLACE_STEP_VIEWS = 120.0


class PlaceFloor:
    """«Где я» одного дома: ямы мест, их файлы в одометрии тела и узлы места в общем ядре."""

    def __init__(self, rt):
        self.rt = rt
        self._places = None                # этаж места
        self._places_proj = None
        self._place_cur = None
        self._place_prev = None
        self._place_dug_since = 0.0        # путь тела от последнего вырытого вида места

    def _scene_layout(self, image) -> "np.ndarray":
        """Раскладка места — периферия прямого взгляда (внешняя треть колец) ⊕ цвет тех же клеток, каждая половина
        единичной. Место есть геометрия всего поля, а не фовеированная сцена: фовея мест не различает. Равномерная
        сетка точнее, но у её клеток нет эксцентриситета, а значит и масштаба — это второй глаз (`planning/rejected.md`)."""
        import numpy as _np
        from adapters.eye import RINGS
        # тот же прямой взгляд, что у саккады и сведения: он уже снят и держится с кадром
        _, _, s = self.rt.vision.eye_frame(image)

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        return _np.concatenate([_u(_np.abs(s.z[2 * RINGS // 3:]).ravel()), _u(s.colour)])

    def _places_core(self):
        """Ядро мест — второй экземпляр органа ям вещи (`ThingField`), рождается лениво; вид — раскладка (`_scene_layout`).
        «То же место» решают непрерывность (пока шаг мира объясняет кадр, место длится) и файл — путь тела при видах
        ямы в его одометрии: кандидаты — ямы, чей путь рядом с телом, среди них решает чтение раскладки, не сходство.
        Экземпляра два, потому что семьи признаков разные (`docs/eye.md` §13); «что за чем» — ребро общего ядра."""
        pf = self._places
        if pf is None:
            from adapters.thing_field import ThingField
            pf = self._places = ThingField(band=0.0, span=_PLACE_STEP_VIEWS)
            self._place_cur = None             # яма, в которой тело сейчас
            self._place_known = False          # на последнем событии узнана известная яма
            self._place_pos = None             # положение тела на прошлом кадре
            self._place_unc = float("inf")     # неуверенность одометрии с последнего замыкания, ед. тела — до первого ∞
            self._place_rho = 0.0              # худший дрейф на единицу пути из измеренных замыканиями
            self._place_since = 0.0            # путь с последнего замыкания
            self._place_prev = None            # место, кончившееся последним событием — начало ребра
        return pf

    def _path_gap(self, w, p):
        """Зазор от положения `p` до файла места `w` — пути тела при видах ямы (`ThingField.pose`) → (расстояние,
        ближайшая точка); (inf, None) — поз нет. Файл — точки пути, не диск (петля вокруг квартала накрыла бы диском
        всю карту); курс путь не отдаёт — его отдаёт узнанный вид."""
        import numpy as _np
        pf = self._places_core()
        arr = pf.pose[pf.well == int(w)][:, :2]
        arr = arr[_np.isfinite(arr).all(axis=1)]
        if arr.shape[0] == 0:
            return float("inf"), None
        d = _np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1])
        k = int(_np.argmin(d))
        return float(d[k]), arr[k]

    def _path_gaps(self, p, exclude: "int | None" = None) -> dict:
        """Тот же зазор, что `_path_gap`, до файлов ВСЕХ живых мест одним чтением поз → {яма: расстояние}; `exclude` —
        яма, которая не кандидат (кончившееся место). Яма без поз — `inf`."""
        import numpy as _np
        pf = self._places_core()
        arr = pf.pose[:, :2]
        well = pf.well
        fin = _np.isfinite(arr).all(axis=1)
        d = _np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1])
        best = _np.full(int(well.max()) + 1 if well.size else 0, _np.inf)
        _np.minimum.at(best, well[fin], d[fin])
        return {int(w): (float(best[w]) if int(w) < best.size else float("inf"))
                for w in pf.alive() if w != exclude}

    def plan_wells(self) -> set:
        """Ямы мест, которые мысль держит впереди (`Runtime._plan`, узлы «место:p»); читают руль и чтение места после
        разрыва мира."""
        return {int(str(k)[len("место:p"):]) for k in self.rt._plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

    def _place_proj(self):
        """Проектор гиппокампа (`_SCENE_UNITS`) — одна проекция на обе половины эпизода, место и вещь."""
        pr = self._places_proj
        if pr is None:
            from core.primitives import Projector
            pr = self._places_proj = Projector(_SCENE_UNITS, _SCENE_SEED)
        return pr

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def _place_phases(self, view) -> "np.ndarray | None":
        """Фазы места для эпизодов — проекция средней раскладки ямы."""
        import numpy as _np
        w = self._place_index(view)
        look = self._places_core().portrait(w) if w is not None else None    # декоррелирован — как у вещи
        if look is None:
            return None
        return _np.asarray(self._place_proj().project(look), dtype=float) % (2 * _np.pi)

    def _place_moment(self, f, body, event: bool, event_since: bool, cut_since: bool) -> dict:
        """«Где я» по раскладке `f` одного мига. `event` — этот миг есть событие мира; `event_since` — событие было с
        прошлого чтения (медленный путь конвейера читает не каждый миг — защёлка); `cut_since` — с прошлого чтения мир
        рвался (неожиданность ≥ 1). `body` — тело либо поза мига (`process.body.Pose`): место правит её, в живое тело
        поправку вносит хозяин (`Body.take_fix`); второй системы координат нет.
        Событие кончает место, и ряд необъяснённых кадров — одна граница. Затем кандидаты — ямы, чей путь в окне шага ⊕
        неуверенности одометрии; чтение раскладки может отказать, и тогда, пройдя высоту глаза, тело роет новую яму.
        Узнанный вид правит положение и курс тела своей позой; неуверенность растёт с путём по худшему дрейфу.
        → {view, known, n_views, stretch}."""
        import numpy as _np
        pf = self._places_core()
        if f.size == 0 or not _np.any(f):
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        p = None
        step = 0.0
        if body is not None:
            p = _np.array([float(body.x), float(body.y)])
            if self._place_pos is not None:
                step = float(_np.hypot(*(p - self._place_pos)))
            self._place_pos = p
            self._place_unc += step * self._place_rho
            self._place_since += step
            self._place_dug_since += step
        cur = self._place_cur
        if event_since:
            # граница: место кончилось, тело в переходе — до первого объяснённого кадра ничего не роется. Границу
            # ставит событие мира, не сходство раскладок: раскладка меняется медленно, и места сцепились бы.
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            cur = None
            self._place_dug_since = 0.0                      # переход: путь до рождения нового места считается от границы
            if cut_since:
                self._place_unc = float("inf")               # разрыв мира: ни где я, ни куда смотрю
            if event:
                return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
            # событие было на пропущенном миге, а этот объяснён — он и есть первый кадр следующего места
        prev = self._place_prev
        if (cur is None and prev is not None and p is not None and _np.isfinite(self._place_unc)
                and self._path_gap(prev, p)[0] <= step + self._place_unc):
            # переход длится, пока тело на пути кончившегося места: чтение здесь узнало бы соседа, рытьё родило бы яму
            # на чужом пути. Следующее место начинается, где путь прежнего кончился; оттуда и считается высота глаза.
            self._place_dug_since = 0.0
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        known = False
        same = cur
        if cur is None:
            same, hit = None, None
            if p is not None and pf.where.shape[0]:
                # был ли я здесь: чтение среди ям, чей путь в окне шага ⊕ неуверенности (до первого замыкания окно
                # бесконечно). Чтение умеет отказать (норма одного шага), поэтому окно вправе быть широким.
                # Кончившееся место не кандидат: оно побеждало бы свежестью видов, и замыкание мерило бы дрейф нулём.
                gaps = self._path_gaps(p, exclude=prev)
                near = [w for w, dist in gaps.items() if dist <= step + self._place_unc]
                # после разрыва мира окно бесконечно — первыми читаются места, что мысль держит впереди (ожидание, где
                # окажется тело); отказ — тогда среди всех
                planned = [w for w in near if w in self.plan_wells()] if not _np.isfinite(self._place_unc) else []
                if planned:
                    same, _share, _ev, hit = pf.read([f], among=planned)
                if same is None and near:
                    same, _share, _ev, hit = pf.read([f], among=near)
            known = same is not None
            if known:
                if not _np.isfinite(self._place_unc):
                    # переставленное тело узнало вид, а вид помнит, откуда увиден: положение и курс — его поза,
                    # неуверенность — размах пути места (ближайшая точка пути не точнее любой другой)
                    q = _np.asarray(pf.pose[int(hit)], dtype=float)
                    body.x, body.y, body.heading = float(q[0]), float(q[1]), float(q[2]) % (2 * _np.pi)
                    p = q[:2].copy()
                    pts = pf.pose[pf.well == int(same)][:, :2]
                    pts = pts[_np.isfinite(pts).all(axis=1)]
                    self._place_unc = float(_np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]).max()) if pts.size else 0.0
                else:
                    # замыкание петли: узнанный вид даёт положение своей позой — и вдоль пути, не только поперёк.
                    # Поправка — избыток за шагом: ближе шага положение не уточняется. Дрейф мерится с точностью до шага:
                    # замыкание без избытка значит «дрейф меньше шага», а не «нет дрейфа» (ρ = 0 сжало бы окно до шага).
                    q = _np.asarray(pf.pose[int(hit)][:2], dtype=float)
                    dist = float(_np.hypot(*(q - p)))
                    corr = (q - p) * (max(0.0, dist - step) / dist) if dist > step else (q - p) * 0.0
                    if self._place_since > 0.0:
                        # худший дрейф, не последний: окно вправе быть широким — отказать умеет чтение
                        self._place_rho = max(self._place_rho,
                                              max(float(_np.hypot(*corr)), step) / float(self._place_since))
                    body.x, body.y = float(body.x + corr[0]), float(body.y + corr[1])
                    p = p + corr
                    # курс правит узнанный вид, полностью (клетки направления головы садятся по знакомому виду): иначе
                    # курс плывёт от круга к кругу и одометрия уходит за окно
                    body.heading = float(pf.pose[int(hit)][2]) % (2 * _np.pi)
                    self._place_unc = 0.0
                self._place_pos = p
                self._place_since = 0.0
        if cur is None and same is None and body is not None and self._place_dug_since < self.rt._source_eye_h():
            # место рождается вторым видом: новая яма роется, лишь когда без узнавания пройдена высота глаза пути —
            # путь из одной точки не место (ямы-сироты в один вид сбивали бы узнавание и окно)
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        pose = None if p is None else (float(p[0]), float(p[1]), float(body.heading))
        # файл места — путь, не время: вид роется, когда тело прошло от прошлого вида высоту своего глаза; стоя вида
        # не добавляет (виды стоянок сжали бы норму шага, и чтение отказывало бы). Первый вид места роется всегда.
        dug = False
        if cur is not None and body is not None and self._place_dug_since < self.rt._source_eye_h():
            w = cur
        else:
            w = pf.dig([f], float(pf.n), same=same, pose=pose)   # часы места — его же виды
            self._place_dug_since = 0.0
            dug = True
        if cur is None:
            self._place_publish(w, prev=prev, dug=True)         # старт: узел места входит в окно
            self._place_prev = None
        else:
            self._place_publish(w, prev=cur, dug=dug)
        self._place_cur, self._place_known = w, known
        return {"view": f"p{w}", "known": known, "n_views": pf.n_wells, "stretch": f"p{w}"}

    def _place_publish(self, w: int, prev: "int | None", dug: bool) -> None:
        """Осевшее место — узлом общего ядра, как вещь (`publish_thing`): узел «место:p», портрет — средняя раскладка
        ямы проекцией ядра. На смене места — долговременное ребро прежнее → новое (`plant_edge(durable=…)`)."""
        import numpy as _np
        bc = self.rt.substrate.belief_core
        # вход в окно — на старте и на вырытом виде (портрет сменился); между ними тот же перцепт держит узел (`touch`)
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        # портрет декоррелирован (чем место отличается от всех виденных): раскладки мест делят дорогу и небо, и без
        # вычитания среднего ребро одного места читалось бы у всех
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = _np.asarray(bc._project(look), dtype=float) % (2 * _np.pi)
        # окно от глаза не сворачивает чанков и заряда узлу места не даёт (его читает только ночь чанков)
        bc.accrete_window([(f"место:p{w}", xt)], chunk_min=0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = _np.asarray(bc._project(lp), dtype=float) % (2 * _np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> dict:
        """«Где я» — the read side of the place map: {view, known, n_places[, ahead_confidence]}; {} while there is no
        place. `known` — the place was recognised on entry, not merely stored. A separate answer from «что вижу»
        (`docs/eye.md` §13)."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        v = f"p{cur}"
        out: dict = {"view": v, "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.rt.gaze.what_is_ahead(steps=1)
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

    def sleep_places(self) -> dict:
        """Ночь для мест тем же законом (`ThingField.night` → `downscaled`): уходят ямы, не пережитые снова, и с ними
        рёбра «место → место», ведущие в них. → {"scene_views": {pruned, left}} — половина ответа `sleep_wave_organs`."""
        out: dict = {}
        pf = self._places
        if pf is not None:
            gone = pf.night()
            if gone:
                # durable edges into a well the night took lead nowhere — dropped with it
                bc = self.rt.substrate.belief_core
                dead = {f"место:p{w}" for w in gone}
                if bc is not None:
                    bc.forget(dead)
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        return out

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест для связки: ямы с файлами, дрейф одометрии на единицу пути, форма эпизода (она у `Episodes`, но
        без места половины эпизода нет); рёбра «место → место» едут с общим ядром. None, пока места не было."""
        pf = self._places
        if pf is None:
            return None
        es = self.rt.episodes._episode_shape
        return {"places": pf.to_dict(), "rho": float(self._place_rho),
                "episode_shape": list(es) if es is not None else None}

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        if not d or not d.get("places"):
            return
        from adapters.thing_field import ThingField
        self._places = ThingField.from_dict(d["places"])
        # просыпается нигде: неуверенность ∞, места нет — первый кадр читает среди всех ям, место сна наравне с прочими
        # (место сна приором рыло бы в себя виды новой одометрии). Дрейф на единицу пути — свойство тела, едет со связкой.
        self._place_cur, self._place_known, self._place_pos, self._place_prev = None, False, None, None
        self._place_unc, self._place_rho, self._place_since = float("inf"), float(d["rho"]), 0.0
        es = d.get("episode_shape")
        if es is not None:
            self.rt.episodes._episode_shape = tuple(es)
