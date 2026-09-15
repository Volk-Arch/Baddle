"""ЭТАЖ МЕСТА — ЯМЫ ИЗ ЦЕЛЫХ РАСКЛАДОК, ФАЙЛ МЕСТА В ОДОМЕТРИИ ТЕЛА (09-09).

⊙ Перенесено из `api/runtime_sensors` как есть: орган держит СВОЁ — ямы, их файлы, одометрию с её
честной неуверенностью, дрейф на единицу пути — и спрашивает у дома ровно три вещи: разложение
кадра (`_eye_frame`), шаг мира (`_world_step`) и единицу пути тела — высоту глаза источника
(`_source_eye_h`). ⊗ Прежде высота глаза бралась у потока напрямую (`_video_stream._depth_law`) —
этаж места лазил в чужой карман за законом источника.
"""
from __future__ import annotations

# Поле гиппокампа, в котором живут обе половины эпизода. ⚠ Результат ЗАВИСИТ ОТ РОЗЫГРЫША ПРОЕКЦИИ, и
# это свойство, а не дефект: `_project` бросает ~900-мерную раскладку в столько фаз, и сколько
# структуры переживёт — дело случайной матрицы. На четырёх сидах при 256 юнитах проба рантайма читает
# медиану 2.4-6.7 м при 67-100% внутри десяти метров. Расширение до 512 НЕ успокаивает (54-100%) —
# поэтому ширина домашняя, а сид — свой у `BeliefCore`, выбранный за то, что не выбирался. Число пробы
# читать как ОДИН розыгрыш, а не как ожидание.
_SCENE_UNITS = 256
_SCENE_SEED = 42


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
        """МЕСТО ЧИТАЕТСЯ ПЕРИФЕРИЕЙ — тем же глазом, но не тем же чтением, что вещь.

        ⭐⭐ Диссоциация мерена, а не объявлена (30 видов маршрута, промах В МЕТРАХ, случайный ноль
        73 м): **фовея места не берёт вовсе — 64.9 м, то есть монетка**; периферия берёт — 4.18 м,
        78.6% в десяти метрах. Причина в предмете: место есть геометрия ВСЕГО ПОЛЯ, а не
        фовеированная сцена, и у зверя scene gist потому и не фовеальный.

        ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛ ВТОРОЙ БАНК — `encode_both(grid=6)`: равномерная сетка 6×6, три октавы на
        клетку, свой цветовой грид. Он и сейчас точнее (3.81 м, 96.4% в десяти метрах), и цена
        замены названа вслух. Но точность эта куплена структурой, которую глаз отвергает по своему
        единственному закону: **масштаб клетки задан её эксцентриситетом**, а у клетки равномерной
        сетки эксцентриситета нет — значит нет и принципиального масштаба, и октавы приходится
        объявлять рукой. Второй банк есть второй глаз; за уход от него платится 0.37 м.
        ⊙ Цвет приходит с ТЕХ ЖЕ клеток (`Sight.colour`), а не своим гридом."""
        import numpy as _np
        from adapters.eye import RINGS
        # ⊙ ТОТ ЖЕ ПРЯМОЙ ВЗГЛЯД, ЧТО У САККАДЫ И У СВЕДЕНИЯ. Здесь стояло ЧЕТВЁРТОЕ за тик
        # разложение кадра ради того же самого взгляда: место читается периферией ПРЯМОГО взгляда,
        # а он уже снят и держится с кадром.
        _, _, s = self.rt._eye_frame(image)

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        return _np.concatenate([_u(_np.abs(s.z[2 * RINGS // 3:]).ravel()), _u(s.colour)])

    def _places_core(self):
        """ЯДРО МЕСТ — ВТОРОЙ ЭКЗЕМПЛЯР ТОГО ЖЕ ОРГАНА ЯМ, ЧТО У ВЕЩИ (`adapters/thing_field`). Вид места есть
        РАСКЛАДКА периферии прямого взгляда (`_scene_layout`), яма — бассейн раскладок одного места,
        чтение — лучевой конец. «То же место» решают два источника, и ни один не есть сходство:
          НЕПРЕРЫВНОСТЬ — пока шаг мира объясняет кадр (нет события), место продолжается;
          ФАЙЛ — яма помнит, ГДЕ её рыли, в одометрии самого тела (интеграл своей скорости по своему
                 курсу, решётчатые клетки), и протяжённость — сколько пути прошло, пока место длилось;
                 на втором круге кандидаты суть ямы, чей файл накрывает положение тела, и среди них
                 решает чтение раскладки. Та же — что тело ПЕРЕНЕСЛО (роадмап ⑦, тот же закон у вещи).
        Разделение органов вынуждено семьёй признаков (`docs/eye.md` §13): у вещи — целый вид фовеи, у
        места — раскладка периферии; механизм ямы один, экземпляра два.
        ⊗ Снесено 09-09: свой `BeliefCore` мест с чанкером окна (capacity 5 · chunk_min 3), погода
          EMA 0.98/0.02, граница по разбросу изменений раскладки (fray), этаж перегонов
          (`_lay_stretch`: рекурсия чанков ⊕ счётчики рёбер ⊕ медиана пролётов). Перегон и есть место
          между двумя событиями; «что за чем» — направленное ребро общего ядра (`plant_edge`)."""
        pf = self._places
        if pf is None:
            from adapters.thing_field import ThingField
            pf = self._places = ThingField(band=0.0)
            self._place_cur = None             # яма, в которой тело сейчас
            self._place_known = False          # на последнем событии узнана известная яма
            self._place_pos = None             # положение тела на прошлом кадре
            self._place_unc = float("inf")     # неуверенность одометрии с последнего замыкания, ед. тела — до первого ∞
            self._place_rho = 0.0              # худший дрейф на единицу пути из измеренных замыканиями
            self._place_since = 0.0            # путь с последнего замыкания
            self._place_prev = None            # место, кончившееся последним событием — начало ребра
        return pf

    def _path_gap(self, w, p):
        """Зазор между положением `p` и файлом места `w` — его путём (позы тела при видах ямы,
        `ThingField.pose`): (расстояние, ближайшая точка пути).
        ⊗ Касательная пути в точке посадки как замыкание по КУРСУ отвергнута прогоном (09-09): путь —
        множество точек с двумя направлениями прохода у перекрёстка, и ложная «потеря» на крутом
        повороте поворачивала нулевой круг на 90° (7 ям, 2 на ≥ 2 кругах). Курс после потери отдаёт
        не геометрия пути, а УЗНАННЫЙ ВИД — своей позой (`see_place`).
        Диск «середина ⊕ полпути» отвергнут замером: пробег вокруг квартала (хорда 22 м, путь 220 м)
        давал радиус 110 м, и один файл накрывал всю карту (09-09)."""
        import numpy as _np
        pf = self._places_core()
        arr = pf.pose[pf.well == int(w)][:, :2]
        arr = arr[_np.isfinite(arr).all(axis=1)]
        if arr.shape[0] == 0:
            return float("inf"), None
        d = _np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1])
        k = int(_np.argmin(d))
        return float(d[k]), arr[k]

    def plan_wells(self) -> set:
        """ЯМЫ МЕСТ, КОТОРЫЕ ДЕРЖИТ МЫСЛЬ ВПЕРЕДИ — путь последнего боя по карте (`Runtime._plan`, узлы «место:p»);
        читают руль (путь впереди, 6) и чтение места после разрыва мира (кандидат первым делом, 09-16)."""
        return {int(str(k)[len("место:p"):]) for k in self.rt._plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

    def _place_proj(self):
        """ПРОЕКТОР ГИППОКАМПА — фазы раскладки и вида в ширине эпизодов (`_SCENE_UNITS`): одна проекция
        на обе половины эпизода место ⊗ вещь, чтобы они жили в одном пространстве."""
        pr = self._places_proj
        if pr is None:
            from core.primitives import Projector
            pr = self._places_proj = Projector(_SCENE_UNITS, _SCENE_SEED)   # ⊗ 09-16: здесь рождалось целое второе ядро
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

    def see_place(self, image, body=None, right=None, wide=None) -> dict:
        """ОДИН КАДР ПОТОКА → ЯМА МЕСТА. `body` — тело с его одометрией (`process.body.Body`: положение и
        курс, каналы в накопителях), если тело её ведёт (`Stream.body`, `Recording.body`); без него место
        живёт одной непрерывностью, и второй круг не узнаётся — честно, а не выдумкой. `right` — второй
        глаз, `wide` — широкий кадр: без пары полю не прочесть ход тела, и путь у тела не растёт.
        Событие — кадр, который шаг мира не объяснил сверх нормы потока (`_world_event`; памятный
        кадр `_frame_memorable` — событие мира ⊕ заряд аппрайзала — другой вопрос, он кладёт
        эпизод). Между событиями раскладка ложится в ту же яму. На событии текущее место
        КОНЧАЕТСЯ (событие и есть его граница), и пока мир не объяснён, тело В ПЕРЕХОДЕ: ряд
        необъяснённых кадров — одна граница, а не граница на кадр, и раскладка кадра-разрыва не
        роется никуда (мерено 09-09: четыре события подряд перебрасывали тело между двумя ямами).
        РАЗРЫВ МИРА — предсказание бесполезно (неожиданность ≥ 1, названный конец шкалы) — значит
        тело не знает ни где оно, ни куда смотрит: неуверенность ∞, все ямы — кандидаты (телепорт
        записи 1.05…1.08 при обычном максимуме 0.9). ⊗ Детектор рывка курса снят 09-10: курс у тела
        свой, каналами, и рывка в нём не бывает — рывок был артефактом компаса, дара судьи.
        Следующее место начинается первым объяснённым кадром: кандидаты — ямы, чей файл — ПУТЬ тела
        (его позы при видах ямы, `ThingField.pose`) — проходит от тела не дальше шага ⊕ неуверенности
        одометрии (кончившееся место кандидатом не бывает — событие и есть его граница; ⊗ обе формы
        «оно тоже кандидат» сцепляли места по сходству, 09-10); среди них решает чтение раскладки, и оно
        умеет отказать — «никто», когда вид сел дальше нормы одного шага (`ThingField.read`), потому окно
        вправе быть широким (∞ до первого замыкания); никого — новая яма.
        ОДОМЕТРИЯ ЧЕСТНА О СЕБЕ: её неуверенность растёт с путём по дрейфу, измеренному на последнем
        замыкании петли (узнанное место говорит, на сколько ушла одометрия, — поправка, и путь с
        неё делит дрейф). Узнанное после потери место отдаёт положение и КУРС — позой того ВИДА, к
        которому осела раскладка (клетки направления головы перестраиваются по знакомому виду), с
        точностью до всего пути места: следующее узнавание сажает. Поправки пишутся в само тело
        (место сбрасывает решётчатые клетки), второй системы координат нет.
        Смена ямы сажает направленное долговременное ребро «место → место» в общее ядро и публикует
        место узлом; каждый кадр место освежается в окне ядра. Отдаёт {view, known, n_views, stretch}."""
        # ⊙ событие кадра — у шага мира; кто не шагнул этим кадром (судья без скана), шагает здесь:
        #   шаг раз на кадр, повторный запрос отдаёт то же прожитое; тело делает шаг пути там же
        _arr, _fr, _pre = self.rt._eye_frame(image, right, wide)
        world = self.rt._world_step(_fr, _pre, body=body)
        ev = bool(self.rt._world_event)
        return self.rt._place_moment(self._scene_layout(image), body, ev, ev,
                                     float(world["surprise"]) >= 1.0)

    def _place_moment(self, f, body, event: bool, event_since: bool, cut_since: bool) -> dict:
        """«ГДЕ Я» ПО РАСКЛАДКЕ ОДНОГО МИГА — всё, что `see_place` делает после шага мира. `f` — раскладка
        периферии прямого взгляда (`_scene_layout`); `event` — сам этот миг есть событие мира; `event_since` —
        событие было с прошлого чтения места (медленный путь конвейера читает не каждый миг, и событие
        пропущенного мига всё равно кончает место — защёлка, как бегущие интегралы тела); `cut_since` — с
        прошлого чтения мир рвался (неожиданность ≥ 1). `body` — тело либо поза того мига (`process.body.Pose`):
        место правит её, а в живое тело поправку вносит его хозяин (`Body.take_fix`)."""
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
            # ГРАНИЦА: место кончилось, тело в переходе — до первого объяснённого кадра ничего не роется.
            # ⊗ Граница «где раскладка перестала быть той же» (событие — лишь повод спросить, кадр события
            #   читается против видов своего места) мерена 09-10 и отвергнута: раскладка меняется медленно,
            #   и каждый кадр похож на предыдущий — места сцепились по сходству в 4 ямы на 4 круга (2 на
            #   ≥ 2 кругах); та же отрава сходства, что у вещи 09-02. Границу ставит СОБЫТИЕ МИРА, не сходство.
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            cur = None
            self._place_dug_since = 0.0                      # переход: путь до рождения нового места считается от границы
            if cut_since:
                self._place_unc = float("inf")               # разрыв мира: ни где я, ни куда смотрю
            if event:
                return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
            # ⊙ событие было на пропущенном миге, а этот объяснён — он и есть первый кадр следующего места
        prev = self._place_prev
        if (cur is None and prev is not None and p is not None and _np.isfinite(self._place_unc)
                and self._path_gap(prev, p)[0] <= step + self._place_unc):
            # ⊙ 09-16: ПЕРЕХОД ДЛИТСЯ, ПОКА ТЕЛО НА ПУТИ КОНЧИВШЕГОСЯ МЕСТА — событие кончило место, но тело ещё
            #   идёт по его файлу: читать здесь среди других ям — узнать соседа (сырьё судьи: старты круга 1 — «прежнее»
            #   5 из 10, 4 ↔ 5), рыть — родить яму на чужом пути (яма 6 на пути 3, кандидатов нет). Ни чтения, ни
            #   рождения: следующее место начинается там, где путь прежнего кончился, и своя высота глаза пути
            #   считается оттуда. Кончившееся место кандидатом при этом не бывает (⊗ 09-10).
            self._place_dug_since = 0.0
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        known = False
        same = cur
        if cur is None:
            same, hit = None, None
            if p is not None and pf.where.shape[0]:
                # БЫЛ ЛИ Я ЗДЕСЬ ПРЕЖДЕ — чтение среди ям, чей путь проходит в окне шага ⊕ неуверенности
                # одометрии; чтение умеет отказать (норма одного шага), поэтому окно вправе быть широким —
                # до первого замыкания оно бесконечно, дальше растёт худшим измеренным дрейфом.
                # ⊗ Кончившееся место кандидатом (09-10, две формы мерены на 4 кругах): в общем чтении оно
                #   побеждало повтор прежнего круга свежестью своих видов, и замыкание на него мерило дрейф
                #   нулём (окно сжималось до шага); вторым чтением после перехода — сцепляло перегоны по
                #   сходству (p1 глотал стретч p2 на каждом круге). Событие мира и есть граница; кто хочет
                #   быть тем же местом после него, узнаётся, как все, — а кончившееся место кандидатом не бывает.
                gaps = {int(w): self._path_gap(w, p) for w in pf.alive() if w != prev}
                near = [w for w, (dist, _q) in gaps.items() if dist <= step + self._place_unc]
                # ⊙ 09-16: ПОСЛЕ РАЗРЫВА МИРА КАНДИДАТ ПЕРВЫМ ДЕЛОМ — МЕСТО, ЧТО МЫСЛЬ ДЕРЖИТ ВПЕРЕДИ (план): окно
                #   бесконечно (ни где я, ни куда смотрю), и чтение среди всей карты путало ту же улицу 47 м назад; план —
                #   ожидание, где тело окажется. Отказ чтения (норма шага) — и тогда среди всех, как прежде.
                planned = [w for w in near if w in self.plan_wells()] if not _np.isfinite(self._place_unc) else []
                if planned:
                    same, _share, _ev, hit = pf.read([f], among=planned)
                if same is None and near:
                    same, _share, _ev, hit = pf.read([f], among=near)
            known = same is not None
            if known:
                if not _np.isfinite(self._place_unc):
                    # ПЕРЕСТАВЛЕННОЕ ТЕЛО УЗНАЛО ВИД, А ВИД ПОМНИТ, ОТКУДА БЫЛ УВИДЕН: положение и курс — его
                    # поза; точность — весь путь места (ближайшая точка пути не лучше любой другой: посадка
                    # на неё промахивалась на 12 м, и круг рыл вторую карту, мерено 09-09)
                    q = _np.asarray(pf.pose[int(hit)], dtype=float)
                    body.x, body.y, body.heading = float(q[0]), float(q[1]), float(q[2]) % (2 * _np.pi)
                    p = q[:2].copy()
                    pts = pf.pose[pf.well == int(same)][:, :2]
                    pts = pts[_np.isfinite(pts).all(axis=1)]
                    self._place_unc = float(_np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]).max()) if pts.size else 0.0
                else:
                    # ЗАМЫКАНИЕ ПЕТЛИ: узнанный ВИД говорит, где тело, — своей позой, тем же источником, что и
                    # после разрыва мира. Поправка — ИЗБЫТОК за шагом: ближе шага положение не уточняется
                    # (поправка до центра файла давала rho 5.2 на единицу пути, мерено 09-09). Дрейф на единицу
                    # пути мерится с точностью до шага (разрешение файла): замыкание без избытка говорит «дрейф
                    # меньше шага», а не «дрейфа нет» — ρ = 0 давало окно в один шаг, и судья эпизодов падал 2/4 → 0/4.
                    # ⊗ 09-14: посадка на БЛИЖАЙШУЮ ТОЧКУ ПУТИ файла правила один поперечный зазор, а шов карты лежит
                    #   ВДОЛЬ улицы: на втором круге тело после разрыва было переставлено на позу вида одним скачком
                    #   (+10 м, −3.1°), ямы до и после перестановки живут в двух одометриях, третий круг пересекает шов
                    #   на яме 4 — и после замыкания на ней видел следующие ямы в 11…12 м вдоль пути при 0.1…0.7 м
                    #   поперёк (диагноз `record_places` ⊕ разложение зазора); поправка одного курса этого не трогала
                    #   (третий круг 15% до и после, промахов окна 5 и 5). Вид помнит, откуда был увиден, — и вдоль тоже.
                    q = _np.asarray(pf.pose[int(hit)][:2], dtype=float)
                    dist = float(_np.hypot(*(q - p)))
                    corr = (q - p) * (max(0.0, dist - step) / dist) if dist > step else (q - p) * 0.0
                    if self._place_since > 0.0:
                        # ⊙ тело помнит ХУДШИЙ свой дрейф: окно кандидатов вправе быть широким — отказать
                        #   умеет чтение; узкое окно (дрейф последнего замыкания) теряло повтор в 3.4 м
                        self._place_rho = max(self._place_rho,
                                              max(float(_np.hypot(*corr)), step) / float(self._place_since))
                    body.x, body.y = float(body.x + corr[0]), float(body.y + corr[1])
                    p = p + corr
                    # ⊙ 09-14: КУРС ПРАВИТ УЗНАННЫЙ ВИД, а не только положение (клетки направления головы садятся по
                    #   знакомому виду — тот же источник, что после разрыва мира): замыкание, правившее одно положение,
                    #   оставляло курсу плыть +3°/круг (carla_live20s: 3.2° → 6.3° к третьему кругу), одометрия уходила
                    #   на 10 м при окне 3 м, и пять стартов из двенадцати третьего круга не видели своей ямы в
                    #   кандидатах (диагноз `record_places`). Файл плотен — вид на кадр, — и курс победившего вида есть
                    #   курс тела в той точке пути; поправка полная, как у позы после разрыва.
                    body.heading = float(pf.pose[int(hit)][2]) % (2 * _np.pi)
                    self._place_unc = 0.0
                self._place_pos = p
                self._place_since = 0.0
        if cur is None and same is None and body is not None and self._place_dug_since < self.rt._source_eye_h():
            # ⊙ МЕСТО РОЖДАЕТСЯ ВТОРЫМ ВИДОМ (09-15): после границы тело в переходе — читает каждый миг среди ям в окне, а
            #   новая яма роется, лишь когда пройдена высота глаза пути без узнавания: путь из одной точки — не место.
            #   ⊗ Яма первым же кадром: два события мира подряд (0.2 с) рожали яму в один вид (7 из 12 ям карты круга — сироты);
            #   сирота кончала прежнее место, и следующий старт снова видел его кандидатом — та же улица 47 м назад читалась
            #   тем же видом, тело прыгало в неё (шов карты: +47 м, −76°); узнанная сирота давала неуверенность 0 и окно в
            #   один шаг — после сна и загрузки 16 стартов из 18 мимо окна (сырьё судьи памяти зрения).
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        pose = None if p is None else (float(p[0]), float(p[1]), float(body.heading))
        # ⊙ ФАЙЛ МЕСТА — ПУТЬ, НЕ ВРЕМЯ (09-14): вид роется, когда тело прошло от прошлого вырытого вида высоту своего
        #   глаза (единица пути тела в законе источника); стоя тело вида не добавляет. ⊗ Вид на кадр: на записи со
        #   стоянками 55% кадров стояли, норма шага поля (cos вид → следующий вид, одна на все ямы) сжималась к 1, и на
        #   третьем круге чтение отказывало 5 стартам из 12 при кандидате в окне — отказы суть стоянки (пути 410 · 930 ·
        #   967 кадров), мерено по сырью прогона 09-14. Первый вид места роется всегда.
        dug = False
        if cur is not None and body is not None and self._place_dug_since < self.rt._source_eye_h():
            w = cur
        else:
            w = pf.dig([f], same=same, pose=pose)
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
        """ОСЕВШЕЕ МЕСТО — УЗЛОМ ОБЩЕГО ЯДРА, тем же путём, что вещь (`publish_thing`): узел «место:p», портрет —
        средняя раскладка ямы проекцией ядра; в кору он уезжает слотом ВЕРЫ. На смене места — направленное
        ДОЛГОВРЕМЕННОЕ ребро прежнее → новое (`plant_edge(durable=…)`): «что за чем» живёт там, где у
        дома есть этот примитив, а не во втором графе."""
        import numpy as _np
        bc = self.rt.substrate.belief_core
        # ⊙ 42: СОБЫТИЕ — старт и вырытый вид (портрет сменился); между ними тот же перцепт держит узел в окне (`touch`)
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        # ⊙ ПОРТРЕТ ДЕКОРРЕЛИРОВАН — чем это место отличается от всех виденных (зубчатая, как у вещи):
        #   раскладки мест делят дорогу и небо, и без вычитания среднего направленное ребро одного
        #   места читалось у всех (мерено 09-09: из p3 «впереди p7» при силе 1.0)
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = _np.asarray(bc._project(look), dtype=float) % (2 * _np.pi)
        bc.accrete_window([(f"место:p{w}", xt)], charge=1.0 if self.rt._frame_memorable else 0.0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = _np.asarray(bc._project(lp), dtype=float) % (2 * _np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> dict:
        """«Где я» — the READ side of the map, which the conversation never had.

        Navigation closed a while ago (`docs/eye.md` §8) and the map has been building itself
        every frame since, but none of it reached language: the substrate could drive through a
        corner and could not say it had been there. This is the same shape as `describe_scene` and
        the voxel's `describe` — the organ answers, the gateway only formats — and it is a pure
        READ: everything below was already computed by the eye on the frames that went past.

        ⊙ It is a SEPARATE answer from «что вижу», not a longer one. The ventral branch answers
        «что это» and the medial branch «где я»; they run on the same frame and want opposite
        things from it (`docs/eye.md` §13), so folding them into one line would be merging
        two organs in the prompt after keeping them apart everywhere else.

        ⚠ Every field can be absent and NONE is invented. `known` is DEEPENED, not «is this view in the store»:
        the store-membership reading is always true, so it would be a word that cannot fail (`place_reader_probe`
        B: 79% on a first lap against 100% on later ones — it separates, which is the whole reason to say it).
        ⊗ 09-14: имя места по тому, что в нём стоит (`_place_name`), снято — текста эпизода не писал никто с 08-31."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        v = f"p{cur}"
        out: dict = {"view": v, "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.rt.what_is_ahead(steps=1)
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

    def sleep_places(self) -> dict:
        """НОЧЬ ДОХОДИТ ДО МЕСТ — одним законом дома (`ThingField.night` → `downscaled`): не пережитое
        снова уходит; ребро «место → место», ведущее в яму, которой орган больше не держит, — дорога в никуда, и
        уходит с ямой (⊗ мост через умершую яму a→b мерен и не окупился: 31% на шаг вперёд с ним и без).
        Возвращает {орган: {pruned, left}} — половину ответа `sleep_wave_organs`."""
        out: dict = {}
        pf = self._places                      # ядро мест спит тем же законом, что и вещи
        if pf is not None:
            gone = pf.night()
            if gone:
                # …and the succession forgets the places the night took: a durable edge naming a
                # well the organ no longer holds is a road to nowhere — dropped with the place.
                bc = self.rt.substrate.belief_core
                dead = {f"место:p{w}" for w in gone}
                if bc is not None:
                    for ek in [k for k in bc._durable_edges if k[0] in dead or k[1] in dead]:
                        bc._durable_edges.pop(ek, None)
                    bc._base_asym = None
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        return out

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест переживает перезапуск: ямы мест с файлами (`ThingField.to_dict`), дрейф одометрии на единицу пути,
        форма эпизода. Рёбра «место → место» — долговременные в общем ядре и едут с ним. None, пока места не было.
        ⊙ Форма эпизода — у гиппокампа (`Episodes`), но едет она в карте мест: половины эпизода нет без места."""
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
        # ⊙ ПРОСНУЛОСЬ НИГДЕ (09-15, судья памяти зрения): положение ∞, места нет — первый же кадр читает среди ВСЕХ ям,
        #   и та, где уснуло, кандидат наравне с прочими. ⊗ «Последнее место — приор» (`cur` из связки): проснувшееся тело
        #   рыло в него виды из новой одометрии до первого события (120 кадров), а место сна было исключено из кандидатов
        #   как «кончившееся». Дрейф одометрии на единицу пути — прожитое свойство тела, едет со связкой (не ноль после сна).
        self._place_cur, self._place_known, self._place_pos, self._place_prev = None, False, None, None
        self._place_unc, self._place_rho, self._place_since = float("inf"), float(d["rho"]), 0.0
        es = d.get("episode_shape")
        if es is not None:
            self.rt.episodes._episode_shape = tuple(es)
