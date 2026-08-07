"""MetaDriveWorld — мир для проб на движке MetaDrive, в том же контракте, что носила песочница.

⊙ ЗАЧЕМ. Песочница (`drive_world`) была самописным numpy-растеризатором: 777 строк, из них 403 —
рисование строк и дисков. Она не могла 1024 (481 мс на кадр против 33, которых просит 30 fps) и
была БЕДНА — дорога, редкие столбики и «встречка», то есть объектному этажу и редкому классу
учиться было не на чем. Мерено на этой машине:

    окно        трафик   шаг    камеры   ВМЕСТЕ    песочница
    256×144     0.05     21.3    2.6      23.9      35.2
    1024×576    0.05     36.3   11.5      47.8     480.7

Цену держит ТРАФИК, а не пиксели: с 256 до 1024 рост 1.5× (рендер идёт на GPU), у песочницы 13.7×.

⊙⊙ ЧЕМ ЭТО НЕ CARLA. Роли разные, и это не вкус: CARLA живёт на своём интерпретаторе без torch за
внешним `CarlaUnreal.exe` и обслуживает ЖИВОЙ заезд через кольцо. Роль же песочницы — быстрый
seeded мир В ПРОЦЕССЕ, который 16 проб дёргают синхронно между тиками субстрата. MetaDrive занимает
именно её. ⚠ Плата — старт мира 10-13 с против мгновенного у песочницы.

⚠⚠ TORCH ИМПОРТИРУЕТСЯ ПЕРВЫМ, И ЭТО НЕ СТИЛЬ. `panda3d.core`, загруженный раньше torch, ломает
загрузку `c10.dll` (`OSError: [WinError 1114]`). Проверено в обе стороны и сужено до panda3d — cv2,
shapely, lxml, psutil, pygame, gymnasium с torch уживаются все. Обратный порядок работает.

⊙⊙⊙ ГЛУБИНА НЕ ЗАВОДИТ ТРЕТЬЕГО ЗАКОНА. Буфер panda3d нелинеен, но near/far ОБЪЯВЛЕНЫ, значит он
линеаризуется точно: `z = n·f/(f − buf·(f−n))` — метры. А метры в канал субстрата переводит уже
написанный `carla_host.nearness`, потому что это ФИЗИЧЕСКИ ТОТ ЖЕ СЛУЧАЙ (метрический мир с камерой
глубины), и memory прямо велит брать глубину только им. Отсюда и `depth_law` тот же, что у CARLA.
⚠ Точность буфера меряна: `to_float=True` даёт 6406 уровней против 55 у uint8, и они сгущены вблизи —
там, где езде и нужно.
"""
from __future__ import annotations

# ⚠ ДО panda3d — см. шапку. Импорт стоит здесь намеренно и переставлять его нельзя.
import torch  # noqa: F401

import math
import os

import numpy as np

from process.carla_host import H_PER_M, VIEW_M, V_DESIGN_H, nearness
from utils.swallow import swallowed

# Семантика MetaDrive идёт цветом Cityscapes; учителю субстрата нужны его четыре метки
# (0 прочее · 1 асфальт · 2 стоп-линия при КРАСНОМ · 3 пешеход). ⊙ Источник БОГАЧЕ цели — здесь
# лежат ещё машина, грузовик, тротуар, небо, знак, разметка; они не выбрасываются из принципа, а
# ждут потребителя (редкий класс, объектный этаж). Пока сводим к тому, что учитель умеет читать.
_SENSOR_OFFSET = (0.0, 0.8, 1.5)       # посадка камеры на машине — объявление MetaDrive, не наше
_SENSOR_HPR = (0.0, -5.0, 0.0)
_SEM_ROAD = (128, 64, 128)
_SEM_CROSSWALK = (55, 176, 189)
_SEM_PED = (220, 20, 60)

#: ⊙⊙⊙⊙ ПЛОТНОСТЬ МИРА — ОДНО ЧИСЛО НА ВЕСЬ ПРОЕКТ. Меняется здесь либо через
#: `BADDLE_WORLD_W/H` (стресс-прогон), и НИГДЕ БОЛЬШЕ: проба, называющая размер сама, назавтра
#: судит не ту плотность. ⚠ Мир при 1024 идёт ~79 мс на кадр против ~10 при 256 — это плата за
#: то, чтобы линейка совпадала с предметом.
#: ⭐ УМОЛЧАНИЕ — 1024, И ЭТО И ЕСТЬ ПЕРЕХОД. Оно стояло на 256 не по выбору, а потому что при
#: 1024 тонкий тракт не укладывался (79 мс против 6). Теперь цена ИНВАРИАНТНА к плотности —
#: тонкий ×1.5, толстый ×1.5 при 16× пикселей, и гейт это подтверждает, — значит держать пробы
#: на плотности, которую продакшен покидает, больше нечем оправдать.
WORLD_W = int(os.environ.get("BADDLE_WORLD_W", 1024))
WORLD_H = int(os.environ.get("BADDLE_WORLD_H", 576))

#: ⭐ САМОВОЗВРАТ РУЛЯ — сколько МЕТРОВ качения нужно, чтобы отпущенный руль ушёл к нулю в e раз.
#: Свойство инструмента, а не решения: стабилизирующий момент рождается уводом шины, поэтому мерой
#: тут путь, а не время (стоя руль не возвращается вовсе — припаркованная машина держит вывернутые
#: колёса). Порядок — примерно длина машины: за пару корпусов свободный руль распрямляется.
#: ⚠ Единственная константа, которую эта модель заводит, и у неё есть, чем её мерить: угол против
#: прожитой боковой перегрузки (`g_lat`) — тот же провод, что ждёт сцепление и мозжечок.
WHEEL_RETURN_M = 4.0
#: …и сколько СЕКУНД нужно руке, чтобы довести руль до заданного угла. Это другой орган и другая
#: мера: повернуть руль можно и на стоянке, где качения нет вовсе. Равновесие при удержании выходит
#: само: θ = команда / (1 + v·T/L) — на скорости тот же нажим даёт меньший угол, ровно как в машине,
#: где стабилизирующий момент растёт со скоростью. Держать поворот = продолжать действовать.
WHEEL_ARM_S = 0.2

# ⊗ «Круг» здесь ОДИН и определён однозначно — пройденный маршрут (эпизод MetaDrive). Первая версия
# держала два определения разом (счётчик эпизодов И метры пути), и второе молча затирало первое:
# у одной величины не может быть двух источников, даже когда они «обычно согласны».


#: Живой мир процесса. ⊙⊙ Движок MetaDrive — ГЛОБАЛЬНЫЙ СИНГЛТОН: второй `MetaDriveEnv` в том же
#: процессе падает («Can not call this API after engine initialization»). Пробы же часто строят мир
#: по разу на прогон (два сида, ступени школы), и это законно. Поэтому новый мир ВЫТЕСНЯЕТ старый —
#: свойство движка несёт адаптер, а не каждая проба по отдельности.
_LIVE: "MetaDriveWorld | None" = None


class MetaDriveWorld:
    """Контракт песочницы поверх `MetaDriveEnv`.

    Единицы — МЕТРЫ и м/с, как у CARLA, а не аркадные единицы песочницы. Так и должно быть: мир
    ОБЪЯВЛЯЕТ свою геометрию (`depth_law`), а субстрат её читает — метров он не знает ни в одном
    органе, и нормирует всё объявленным темпом `v_design`. Безразмерное остаётся безразмерным:
    `car_x` — по-прежнему смещение в долях полуширины дороги, где |x| > 0.92 значит «съехал».
    """

    #: Шаг физики MetaDrive — не наш выбор, а его собственная константа.
    PHYS_S = 0.02

    def __init__(self, w: "int | None" = None, h: "int | None" = None, seed: "int | None" = None,
                 # ⊗⊗⊗⊗ УМОЛЧАНИЕ ПОДНЯТО 0.05 → 0.4 (08-07). Прежнее давало ВОСЕМЬ чужих машин
                 # на весь город, и из этого выросла запись «мир беден» под девятью пунктами
                 # роадмапа — свойство НАСТРОЙКИ, выданное за свойство мира. Мерено
                 # `world_richness_probe`: 0.05 → 8 машин · 0.4 → 72 · 0.8 → 146; видимая даль
                 # падает 254 → 30 высот глаза, а на полном заезде при 0.8 появляются 19 ударов
                 # против НУЛЯ за 2100 кадров. ⊙ Взято 0.4, а не 0.8: город похож на город, но
                 # разброс по сидам ещё читается.
                 # ⚠⚠ ВСЯ ЕЗДОВАЯ СТАТИСТИКА ДО 08-07 СНЯТА В ПУСТОМ ГОРОДЕ и с новой НЕ СРАВНИМА.
                 # ⊙ Пустой мир остаётся РЕЖИМОМ (`traffic=0.0`): им изолируют субстрат от шума
                 # мира при отладке. Два режима, два вопроса — не одно умолчание на оба.
                 city: bool = True, render_scale: int = 1, traffic: float = 0.4,
                 lights: "list[dict] | None" = None, map_: "int | str" = 3,
                 step_s: float = 0.06, lights_on: bool = True,
                 light_period: float = 8.0, wall_at: "float | None" = None,
                 fov_deg: float = 90.0):
        global _LIVE
        if _LIVE is not None and _LIVE is not self:
            _LIVE.close()                       # движок один на процесс — см. `_LIVE`
        # ⊙⊙⊙⊙ ПЛОТНОСТЬ МИРА — ОДНО ОБЪЯВЛЕНИЕ НА ВСЕ ПРОБЫ (`WORLD_W/H` выше). Двадцать проб
        # вписывали 256×144 каждая у себя, а переход, ради которого всё и делается, — на 1024.
        # Значит КАЖДЫЙ гейт судил плотность, которую продакшен уходит покидать, и правку, живущую
        # только при 1024, показывал ЗЕЛЁНОЙ, ничего о ней не сказав. Поймано 08-01: `field()` при
        # 256 есть тождество, и VITALS с ездовыми пробами сошлись бит в бит на правке, которой не
        # касались. ⇒ пробы БОЛЬШЕ НЕ НАЗЫВАЮТ размер, он приходит из одного места.
        # ⚠ И мир ПЕЧАТАЕТ, на чём считал: результат без плотности, на которой он снят, — не
        # результат. Ровно та же болезнь, от которой лечит `depth_law` и объявление угла.
        w = WORLD_W if w is None else int(w)
        h = WORLD_H if h is None else int(h)
        self.w, self.h = int(w), int(h)
        print(f"[мир] {self.w}×{self.h}", flush=True)   # на какой плотности снят результат
        self.render_scale = max(1, int(render_scale))
        self.seed = 0 if seed is None else int(seed)
        # ⊙ `city` у песочницы означало «резкие 90° углы»; у MetaDrive это сложность карты, и это
        # честный перенос смысла, а не подгонка имени: перекрёстки против плавной трассы.
        self.city = bool(city)
        self._traffic = float(traffic)
        self._map = map_ if not self.city else 5
        self._repeat = max(1, int(round(float(step_s) / self.PHYS_S)))
        self.step_s = self._repeat * self.PHYS_S

        from metadrive.envs.metadrive_env import MetaDriveEnv
        from metadrive.component.sensors.rgb_camera import RGBCamera
        from metadrive.component.sensors.depth_camera import DepthCamera
        from metadrive.component.sensors.semantic_camera import SemanticCamera

        hi_w, hi_h = self.w * self.render_scale, self.h * self.render_scale
        self.env = MetaDriveEnv(dict(
            use_render=False, image_observation=True, norm_pixel=False,
            sensors=dict(rgb=(RGBCamera, hi_w, hi_h),
                         depth=(DepthCamera, self.w, self.h),
                         sem=(SemanticCamera, self.w, self.h)),
            vehicle_config=dict(image_source="rgb"),
            # ⚠⚠ ШАГ МИРА РАВЕН ШАГУ ПОТРЕБИТЕЛЯ, И ЭТО ВЫВЕДЕНО. По умолчанию `decision_repeat = 5`,
            # то есть `env.step` крутит 0.1 с разом — запрос на 0.06 округлялся в ОДИН такой шаг, и
            # мир шёл на 67% быстрее запрошенного. Единица чинит темп, но платит накладные `env.step`
            # (наблюдение, info, менеджер агентов) трижды за кадр: 41 → 107 мс. Правильное число —
            # `step_s / PHYS_S`: один вызов на один кадр пробы, темп точен, накладные разово.
            # ⊙ Действие при этом держится все подшаги — то же удержание нулевого порядка, каким
            # песочница держала руль в своих ~16 мс подшагах.
            decision_repeat=self._repeat,
            # ⊙⊙⊙ МИР НЕПРЕРЫВЕН — АВАРИЯ ЭТО СОБЫТИЕ, А НЕ КОНЕЦ СВЕТА. MetaDrive по умолчанию
            # завершает эпизод на съезде, ударе и пересечении сплошной, и после сброса машина стоит
            # в начале маршрута. Для обучающей среды это верно, для НАШЕЙ — нет: у песочницы удар
            # был защёлкнутым событием, мир ехал дальше, и все пробы написаны против этого.
            # ⚠ Мерено, а не предположено: `vestibular_probe` держит руль 0.9 восемьдесят кадров,
            # машина уезжала с дороги, эпизод сбрасывался — и «затяжной поворот» к концу оказывался
            # ПРЯМОЙ (дискомфорт 0.000, два FAIL). Телепорт в начало на каждую царапину — это и не
            # про езду: настоящий водитель после касания продолжает ехать.
            out_of_road_done=False, on_continuous_line_done=False,
            crash_vehicle_done=False, crash_object_done=False, crash_human_done=False,
            traffic_density=self._traffic,
            num_scenarios=1, start_seed=self.seed, map=self._map,
            horizon=10_000, log_level=50,
        ))
        self.env.reset(seed=self.seed)
        _LIVE = self
        self._set_fov(fov_deg)

        # ── состояние в контракте песочницы ──
        self.s = 0.0                 # пройденный путь, м
        self.speed = 0.0             # м/с
        self.car_x = 0.0             # смещение в долях полуширины дороги
        self.heading = 0.0
        self.wheel = 0.0
        self._horizon_frac = None      # мерится по первой же глубине, см. `_measure_horizon`
        self.yaw_rate = 0.0
        self.g_lat = 0.0
        self.g_lon = 0.0
        self.lap = 0
        self.offroad = False
        self.light_dist = 99.0
        self.light_color = "green"
        self.wall_dist = 99.0                   # ⊙окно: МИР — не орган, истину читают пробы
        self.hit_latch = 0
        self.hit_latch_speed = 0.0
        self.lap_clock = 0.0
        self.last_lap_time = 0.0
        self.best_lap_time = 0.0
        # Происшествия за круг — счёт ведёт МИР, потому что он же их и решает. Копятся в текущем
        # круге, на его закрытии переезжают в `last_*` (та же семантика, что была у песочницы).
        self.lap_crashes = 0
        self.lap_reds = 0
        self.last_lap_crashes = 0
        self.last_lap_reds = 0
        self.depth: "np.ndarray | None" = None
        self.semantic: "np.ndarray | None" = None
        self.frame_hi: "np.ndarray | None" = None
        self.depth_back: "np.ndarray | None" = None
        self.semantic_back: "np.ndarray | None" = None
        self.frame_hi_back: "np.ndarray | None" = None
        self._prev_heading = float(self.env.agent.heading_theta)
        self._lens_n, self._lens_f = self._lens()
        # ⊙⊙ СВЕТОФОР И СТЕНА — ПРИБОРЫ НАБЛЮДАТЕЛЯ, а не вход субстрата (Igor 07-31). Проверено по
        # коду: `light_color`/`light_dist`/`wall_dist` читают только пробы (`red_light_chain`,
        # `red_wall_field`, `drive_school`, `semantic_teacher`, `reverse_manoeuvre`) и телеметрия
        # кольца — субстрат не читает их нигде. Он ЗАРАБАТЫВАЕТ глубину стерео-парой и видит
        # светофор глазом; эти поля отвечают на вопрос «а правильно ли он себя повёл», и потому
        # обязаны быть ЧЕСТНОЙ истиной мира, а не подсказкой ему.
        # ⚠ Свет при этом настоящий, а не отметка: `BaseTrafficLight` — видимая модель И воздушная
        # стена на полосе, так что встречный поток ему подчиняется, а глаз его видит.
        self._light = None
        self._light_lane = None
        self._light_s = 0.0
        self._light_prev_dist = None
        self._light_phase = 0.0
        self._light_t = 0.0
        self._light_dur = float(light_period)
        self._wall = None
        self._wall_pos = None
        self._wall_at = None if wall_at is None else float(wall_at)
        # lights=[] — «светофоров нет вовсе», как в песочнице: там это была чистая ступень школы
        self._lights_on = bool(lights_on) and not (lights is not None and not lights)
        if self._lights_on:
            self._place_light()
        else:
            self._light_dur = 0.0
        if self._wall_at is not None:
            self._place_wall(self._wall_at)

    # ── геометрия источника ──────────────────────────────────────────────────
    def _lens(self) -> "tuple[float, float]":
        lens = self.env.engine.get_sensor("depth").get_cam().node().getLens()
        return float(lens.getNear()), float(lens.getFar())

    def _set_fov(self, deg: float) -> None:
        """⊙⊙ 90° — ЭТО ВОССТАНОВЛЕНИЕ КАЛИБРОВКИ, А НЕ РАСШИРЕНИЕ. Субстрат откалиброван на опорном
        шаге **21 угл.мин/px при 256** (`docs/vision-channel.md` §10septies ⑥, §⑨bis), а это ровно
        `90°·60/256`. Камера MetaDrive по умолчанию даёт 65°×39.4° — у́же объявленного, и переезд
        внёс это молча.

        ⚠⚠ И ЭТОГО НЕ ХВАТАЕТ — мерено, вопреки моему же ожиданию. Субстрат правит руль по коридору,
        краёв которого не видит, и калибровочный угол края НЕ ОТКРЫВАЕТ:
            FOV    строк с обоими краями    |car_x| медиана
            65°            0                     1.80
            90°            0                     0.99      ← умолчание здесь
           100°            1                     0.15
           130°            7                     0.10
        Скачок лежит между 90° и 100°, ровно там, где край дороги впервые входит в кадр. То есть
        90° возвращают ПОЛОВИНУ (1.80 → 0.99, всё ещё полуширина от центра), а не всё, и стоят они
        здесь по праву калибровки, а не потому что чинят езду.
        ⊗ Дальше НЕ расширять молча: доки говорят, что прямолинейной камерой за ~120° нельзя (нужен
        фишай или несколько камер), и угол с плотностью решаются ПАРОЙ — при той же ширине кадра
        шире угол значит грубее шаг пикселя, а фовея объявлена в пикселях. Это открытый пункт
        roadmap «РАЗМАХ ПОЛЯ ЗРЕНИЯ», и теперь у него есть цена в поведении."""
        for nm in ("rgb", "depth", "sem"):
            try:
                self.env.engine.get_sensor(nm).get_cam().node().getLens().setFov(float(deg))
            except Exception:
                swallowed()

    def fov_deg(self) -> float:
        lens = self.env.engine.get_sensor("depth").get_cam().node().getLens()
        return float(lens.getFov()[0])

    def depth_law(self) -> tuple:
        """Сенсорный контракт для проекции поля — ТОТ ЖЕ, что у CARLA, потому что случай тот же:
        метрический мир, чья глубина переведена в близость одним законом (`carla_host.nearness`).
        Ни новой формы, ни новых чисел здесь не заводится."""
        # ⊙ Шестым членом — ГЕОМЕТРИЯ КАМЕРЫ (высота глаза, УГОЛ): по ней поле читает дальность
        # ПО СТРОКЕ (угловое понижение), а не по пикселю глубины. Объявляет источник, знающий свою
        # оптику; поле не угадывает.
        # ⚠⚠ УГОЛ, А НЕ ФОКУС В ПИКСЕЛЯХ. Здесь стоял `f = 0.5·W_мира` — фокус в пикселях ИСТОЧНИКА
        # (1024). А поле читает карту, уже понижённую `_sample_field` до опорной сетчатки (256), и
        # применяло к ней чужую длину: мерено `f` объявленный 512 против 128, которые подразумевает
        # сама карта — ровно вчетверо, и нижняя строка кадра читалась как 10.8 м вместо 2.7.
        # Длина передискретизацию НЕ переживает, угол переживает — он безразмерен.
        # ⊗ Из контракта ушли: закон канала с масштабом (поле дальность у канала больше не
        # спрашивает), подогнанный профиль линейки дороги и половина ширины МОЕГО тела, которую
        # объявлял тот, кто описывает дорогу. Осталось то, чего поле не может знать само.
        # ⊗⊗⊗⊗ И ТРЕТИЙ ЧЛЕН — НАКЛОН КАМЕРЫ, БЕЗ КОТОРОГО ГОРИЗОНТ НЕ ТАМ. Камера смотрит вниз на
        # 5° (`_SENSOR_HPR`), то есть горизонт лежит ВЫШЕ середины кадра примерно на 45 строк, — а
        # и поле (`EyeField._grid`), и чувство темпа считали его ровно посередине. Величина
        # ОБЪЯВЛЕНА миром и просто не доезжала до потребителя: тот же класс, что `_sf` этим утром,
        # только здесь умолчание не в `getattr`, а в формуле.
        # ⊙ Признак был измерен ДО находки и назван числом: чувство темпа переоценивало истинную
        # скорость в **1.55-1.74 раза** устойчиво на всех трёх сидах, а `v ∝ 1/d²` даёт ровно такой
        # множитель при смещении горизонта на 45 строк. Пре-регистрация: если причина эта, после
        # правки переоценка обязана сойти к ~1.0; если нет — искать дальше, а не подкручивать.
        # ⊙ Доля высоты, а не строка: контракт переживает передискретизацию, как и угол.
        # ⊗⊗ И ОНА МЕРЕНА, А НЕ ВЫВЕДЕНА ИЗ `_SENSOR_HPR`. Первая версия считала горизонт по
        # объявленному наклону −5° и дала строку 243 против ИЗМЕРЕННОЙ 254 — константа в этом файле
        # лишь ЗЕРКАЛИТ умолчание MetaDrive («объявление MetaDrive, не наше»), а зеркало не обязано
        # совпадать с оригиналом. Мир знает свою глубину и может спросить себя напрямую: земля
        # уходит вдаль монотонно, небо стоит на пределе, и первая строка, где близость перестаёт
        # быть нулём, и есть горизонт. Меряется ОДИН раз (посадка камеры за прогон не меняется) —
        # иначе поехала бы форма держимой картины.
        return {"fov_deg": self.fov_deg(), "v_design": V_DESIGN_H,
                "horizon_frac": float(self._horizon_frac if self._horizon_frac is not None else 0.5)}

    def _measure_horizon(self, dep) -> None:
        """Горизонт по СВОЕЙ глубине — верхняя строка, где близость перестала быть нулём."""
        if self._horizon_frac is not None:
            return
        d = np.asarray(dep, dtype=float)
        if d.ndim != 2 or d.shape[0] < 8:
            return
        h, w = d.shape
        col = d[:, w // 2 - 12:w // 2 + 12].mean(axis=1)
        gi = np.flatnonzero(col > 1e-6)
        if gi.size:
            self._horizon_frac = float(gi[0]) / float(h)

    # ── восприятие ───────────────────────────────────────────────────────────
    def _depth_m(self, **kw) -> np.ndarray:
        """Буфер глубины → МЕТРЫ. Обратное преобразование проекции, а не подгонка: у panda3d
        `buf = (f/(f−n))·(1 − n/z)`, значит `z = n·f/(f − buf·(f−n))`. Оба плана ОБЪЯВЛЕНЫ линзой.
        ⚠ `kw` — та же поза, что у цвета и семантики. Без неё глубина оставалась ПЕРЕДНЕЙ при
        взгляде назад (`depth_back` совпадал с `depth` бит в бит) — третий случай одного и того же
        в этом файле: канал выглядит подключённым и не срабатывает."""
        buf = np.asarray(self.env.engine.get_sensor("depth").perceive(to_float=True, **kw),
                         dtype=float)
        if buf.ndim == 3:
            buf = buf[..., 0]
        n, f = self._lens_n, self._lens_f
        return (n * f) / np.maximum(f - buf * (f - n), 1e-9)

    def _semantic(self, rgb: np.ndarray) -> np.ndarray:
        """Цвет Cityscapes → четыре метки учителя. ⚠ Метка 2 («стоп-линия при КРАСНОМ») ставится
        только когда красный ДЕЙСТВИТЕЛЬНО горит — иначе это был бы прогноз-храповик: канал,
        который учит «здесь тормозят» независимо от того, тормозить ли."""
        out = np.zeros(rgb.shape[:2], dtype=np.uint8)
        r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)

        def _is(c):
            return (r == c[0]) & (g == c[1]) & (b == c[2])

        out[_is(_SEM_ROAD) | _is(_SEM_CROSSWALK)] = 1
        if self.light_color == "red":
            out[_is(_SEM_CROSSWALK)] = 2
        out[_is(_SEM_PED)] = 3
        return out

    def render(self, eye_shift: float = 0.0, back: bool = False) -> np.ndarray:
        """Снять кадр и покрасить каналы. `eye_shift` — сдвиг глаза в МЕТРАХ вбок (вторая камера
        стереопары); `back` — взгляд назад. Оба идут «займом камеры» (`perceive(position=…, hpr=…)`),
        то есть тем же механизмом, которым MetaDrive рендерит с чужой позиции."""
        eng = self.env.engine
        # ⚠⚠ МОЛЧАЛИВЫЙ СТЫК, ПОЙМАННЫЙ ЗАМЕРОМ. `perceive` применяет `position`/`hpr` ТОЛЬКО когда
        # задан `new_parent_node` — без него они принимаются и игнорируются. Первая версия просила
        # взгляд назад одним `hpr` и получала кадр БАЙТ В БАЙТ передний (средняя разница 0.0), то
        # есть тракт был построен, подключён, описан — и не срабатывал ни разу. Мерить надо было не
        # «зовётся ли», а «отличается ли картинка».
        kw = {}
        if back or eye_shift:
            ox, oy, oz = _SENSOR_OFFSET
            kw = dict(new_parent_node=self.env.agent.origin,
                      position=(ox, oy + float(eye_shift), oz),
                      hpr=((180.0, _SENSOR_HPR[1], 0.0) if back else _SENSOR_HPR))
        hi = np.asarray(eng.get_sensor("rgb").perceive(to_float=False, **kw), dtype=np.uint8)
        sem_rgb = np.asarray(eng.get_sensor("sem").perceive(to_float=False, **kw), dtype=np.uint8)
        dep = nearness(self._depth_m(**kw))
        if not (back or eye_shift):        # горизонт мерится ТОЛЬКО по прямому взгляду
            self._measure_horizon(dep)
        sem = self._semantic(sem_rgb)
        # ⊙ RENDER_SCALE ПО УМОЛЧАНИЮ ЕДИНИЦА, И ЭТО НЕ ЭКОНОМИЯ. Песочница рисовала вдвое крупнее и
        # усредняла по площади, потому что её собственный растеризатор АЛИАСИЛ — усреднение было
        # лекарством от своей же болезни, названным «оптикой камеры». Движок выбирает сам, так что
        # надстройка лечит то, чего нет: при 1024 она стоила 129 мс рендера против 38 (кадр 2048×1152
        # и семимиллионное усреднение в numpy). Кому нужен крупный кадр для зрителя — просит явно.
        s = self.render_scale
        if s > 1 and hi.shape[0] >= self.h * s:
            frame = hi[:self.h * s, :self.w * s].reshape(self.h, s, self.w, s, 3).mean((1, 3)) \
                      .astype(np.uint8)
        else:
            frame = hi
        if back:
            self.frame_hi_back, self.depth_back, self.semantic_back = hi, dep, sem
        else:
            self.frame_hi, self.depth, self.semantic = hi, dep, sem
        return frame

    # ── физика ───────────────────────────────────────────────────────────────
    def step(self, dt: float, steer: float = 0.0, throttle: float = 0.0,
             reverse: bool = False) -> float:
        # ⊗ Здесь стоял `driven`, наследие снесённой песочницы: тело не читало его НИ РАЗУ, а
        # тридцать семь мест честно передавали `driven=True` в никуда.
        """Прокрутить мир на `dt` секунд. У MetaDrive шаг физики фиксирован, поэтому `dt`
        набирается его шагами — то же, что песочница делала своими ~16 мс подшагами.
        `steer` [-1..1] — руль, `throttle` [-1..1] — газ/тормоз. → кривизна впереди."""
        env = self.env
        n = max(1, int(round(float(dt) / self.step_s)))
        thr = float(throttle)
        if reverse:
            thr = -abs(thr)
        v0 = self.speed
        h0 = self._prev_heading
        _cmd = float(np.clip(steer, -1, 1))
        for _ in range(n):
            # ⊙⊙⊙⊙ РУЛЬ — СОСТОЯНИЕ ТЕЛА, А НЕ ПОЗИЦИЯ (Игорь 08-05: «руление это непрямое действие
            # с обратной связью, руль стремится выпрямиться»). Мерено опытом, а не предположено:
            # MetaDrive СВОЕЙ динамики не имеет — команда 0.6 даёт угол 0.6 в тот же шаг, отпускание
            # даёт 0.0 мгновенно, так что `self.wheel = a.steering` было эхом команды. Значит руля у
            # тела попросту нет, и он наш.
            # ⊙ ВОЗВРАТ ИДЁТ ПО ПУТИ, А НЕ ПО ВРЕМЕНИ, и это не удобство: стабилизирующий момент
            # рождается уводом шины, то есть пропорционален качению. Стоя руль не возвращается вовсе
            # (и это верно — припаркованная машина держит вывернутые колёса), на ходу возвращается
            # тем быстрее, чем быстрее едешь. Одна константа, и у неё физический смысл: сколько
            # МЕТРОВ качения нужно, чтобы руль сам ушёл в ноль в e раз.
            # ⇒ держать поворот = продолжать действовать; прямая дорога держится САМА, и шум
            # разведки перестаёт рулить машиной напрямую — он фильтруется телом.
            # ⊗ И ЭТО ДВА РАЗНЫХ ОРГАНА, а не один: РУКА двигает руль по ВРЕМЕНИ (повернуть можно и
            # на стоянке), а САМОВОЗВРАТ работает по ПУТИ. Первая версия привязала к качению обе
            # половины разом — и руль почти не поворачивался на медленном ходу (мерено: команда 0.6,
            # угол 0.029 за двенадцать шагов). Владелец величины опять оказался не тот.
            self.wheel += (_cmd - self.wheel) * min(1.0, self.step_s / WHEEL_ARM_S)   # рука
            self.wheel *= float(np.exp(-abs(self.speed) * self.step_s / WHEEL_RETURN_M))  # кастор
            _o, _r, term, trunc, info = env.step([float(np.clip(self.wheel, -1, 1)),
                                                  float(np.clip(thr, -1, 1))])
            self._read_hits(info)
            if term or trunc:
                self._reset_episode()
                self.lap += 1
                self.last_lap_time = self.lap_clock
                self.best_lap_time = (min(self.best_lap_time, self.lap_clock)
                                      if self.best_lap_time else self.lap_clock)
                self.last_lap_crashes, self.last_lap_reds = self.lap_crashes, self.lap_reds
                self.lap_clock = 0.0
                self.lap_crashes = self.lap_reds = 0
        a = env.agent
        self.speed = float(a.speed)
        self.heading = float(a.heading_theta)
        # ⊗ Здесь стояло `self.wheel = a.steering` — эхо только что поданной команды (проверено
        # опытом). Угол теперь ВЕДЁТСЯ выше как собственное состояние тела и не перезаписывается.
        self.s += self.speed * float(dt)
        # ВЕСТИБУЛЯР — та же физика, что в песочнице: боковая = центростремительная (yaw·v),
        # продольная = Δv/dt. Отсюда же берётся `yaw_rate`, которого MetaDrive прямо не отдаёт.
        self.yaw_rate = (self.heading - h0) / max(float(dt), 1e-6)
        self._prev_heading = self.heading
        self.g_lat = self.yaw_rate * self.speed
        self.g_lon = (self.speed - v0) / max(float(dt), 1e-6)
        self.car_x = self._lateral()
        # ⊙ СЪЕЗД РЕШАЕТ МИР, а не порог по моей же величине. У MetaDrive есть собственный ответ
        # (`out_of_road`: он знает и обочину, и тротуар, и сплошную), и брать порог поверх `car_x`
        # значило бы заводить второе определение того же — ровно то, чем провинился `lap`.
        self._tick_light(float(dt))
        self.wall_dist = self._dist_to(self._wall_pos)   # ⊙окно: истина мира для проб
        # ⊙ ПРОЕЗД НА КРАСНЫЙ — событие МИРА, и судится геометрией: линия светофора пройдена, пока
        # он красный. Отдельного «нарушения» субстрату не сообщается; это прибор наблюдателя.
        if self.light_color == "red" and self._light_prev_dist is not None \
                and self._light_prev_dist < 90.0 and self.light_dist >= 99.0:
            self.hit_latch |= (1 << 1)
            self.hit_latch_speed = max(self.hit_latch_speed, self.speed)
            self.lap_reds += 1
        self._light_prev_dist = self.light_dist
        self.lap_clock += float(dt)
        return self.nav_hint()

    def _lateral(self) -> float:
        """Смещение в долях полуширины ДОРОГИ — величина безразмерная, и такой она была всегда.

        ⚠⚠ ЗНАМЕНАТЕЛЬ ЗДЕСЬ РЕШАЕТ ВСЁ. Первая версия делила на полуширину ПОЛОСЫ, и машина,
        честно едущая в соседнем ряду, читалась как съехавшая: 99 кадров из 200 давали `offroad`,
        то есть `take_hits` отдавал аварию через кадр и все ездовые пробы тонули в ложных
        происшествиях. У песочницы дорога была одна полоса шириной, и разница не проявлялась.
        Дорога = все полосы своего направления, их и спрашиваем у навигации."""
        a = self.env.agent
        try:
            lane = a.lane
            _lon, lat = lane.local_coordinates(a.position)
            lanes = a.navigation.current_ref_lanes or [lane]
            road_w = sum(float(getattr(x, "width", lane.width)) for x in lanes)
            return float(lat) / max(0.5 * road_w, 1e-6)
        except Exception:
            return 0.0

    def _read_hits(self, info: dict) -> None:
        """Удары МИРА в его же семантике — те же биты, что были у песочницы: 1 съезд · 2 красный ·
        4 встречка · 8 поперечная машина · 16 пешеход · 32 стена."""
        bits = 0
        if info.get("crash_vehicle"):
            bits |= (1 << 2)
        if info.get("crash_human"):
            bits |= (1 << 4)
        if info.get("crash_object") or info.get("crash_building"):
            bits |= (1 << 5)
        # ⊗⊗⊗⊗ СЪЕЗД — УРОВЕНЬ, А НЕ УДАР, и в биты он больше не идёт (08-05, Игорь: «не наказывать
        # каждый кадр за выезд, а поощрять за возврат»). Прежде `out_of_road` подмешивался в маску
        # ударов КАЖДЫЙ кадр, и субстрату сообщалась авария непрерывно: **~50% всех штампов вигора**
        # были −0.65…−1.0 просто потому, что машина ехала по траве. Это наказание ЗА СОСТОЯНИЕ, у
        # него нет градиента — оно не говорит, какое действие помогает, — и возврат на полотно,
        # настоящий АКТ, не получал ничего. Уровень публикуется как `self.offroad`; цена съезда
        # должна прийти от среды (трава хуже несёт) и от цели (маршрут лежит на дороге), не от кнута.
        self.offroad = bool(info.get("out_of_road"))
        if bits:
            self.hit_latch |= bits
            self.hit_latch_speed = max(self.hit_latch_speed, float(self.env.agent.speed))
            self.lap_crashes += 1

    def take_hits(self) -> "tuple[bool, float, int]":
        # ⊙ Латч отдаёт СОБЫТИЯ и только их. Уровень «вне полотна» жил здесь вторым слагаемым и
        # переживал сброс латча, поэтому «съездов» считалось столько, сколько кадров: 329 кадров
        # при ОДНОМ выезде читались как 329 аварий. Уровень спрашивать у `world.offroad`.
        kinds = int(self.hit_latch)
        crashed = bool(kinds)
        speed = max(self.hit_latch_speed, self.speed if crashed else 0.0)
        self.hit_latch = 0
        self.hit_latch_speed = 0.0
        return crashed, (speed if crashed else 0.0), kinds

    # ── маршрут ──────────────────────────────────────────────────────────────
    def nav_hint(self, lookahead_m: float = VIEW_M) -> float:
        """Продолжение дороги ЗА пределом видимого — знаки и навигатор, teacher-grade, как и было.

        ⊗ Первая версия спрашивала курс у ТЕКУЩЕЙ полосы и вернула ровно ноль 60 раз из 60: на
        прямой полосе кривизна ноль ПО ОПРЕДЕЛЕНИЮ, а весь смысл навигатора — заглянуть ЗА неё.
        Тракт, питающийся нулём, пойманный на первом же прогоне. Теперь взгляд перешагивает в
        `next_ref_lanes`, когда упирается в конец своей.

        ⊙ Дальность НЕ выбрана: ровно `VIEW_M` — предел видимого, объявленный тем же законом, что
        и глубина. Ближе навигатор не нужен, там дорога и так видна (MetaDrive гнёт её честно, в
        отличие от аркадного рендера, где поворот был невиден до въезда).
        ⊙ Масштаб выведен: `Δкурс / (π/2)` — «прямой угол внутри взгляда вперёд = полный крен».
        Потребитель (`affordance_field`) клипует единицей, так что 90° и есть его насыщение.
        """
        a = self.env.agent
        try:
            nav = a.navigation
            lane = nav.current_lane
            lon, _lat = lane.local_coordinates(a.position)
            h0 = float(lane.heading_theta_at(max(0.0, min(lon, lane.length))))
            rest = float(lookahead_m) - (lane.length - lon)
            if rest <= 0.0:
                h1 = float(lane.heading_theta_at(lon + float(lookahead_m)))
            else:
                nxt = (nav.next_ref_lanes or [None])[0]
                h1 = (float(nxt.heading_theta_at(min(rest, nxt.length))) if nxt is not None
                      else float(lane.heading_theta_at(lane.length)))
            d = (h1 - h0 + math.pi) % (2.0 * math.pi) - math.pi
            return float(d / (0.5 * math.pi))
        except Exception:
            return 0.0

    def _reset_episode(self) -> None:
        """Сброс эпизода. ⚠ Свои объекты надо СНЯТЬ до него: движок проверяет, что физических тел
        не осталось, и падает assert'ом — тот, кто поставил, тот и убирает. После сброса карта и
        маршрут другие, значит светофор и стена ставятся заново, а не переносятся."""
        eng = self.env.engine
        drop = [o for o in (self._light, self._wall) if o is not None]
        if drop:
            eng.clear_objects([o.id for o in drop])
        self._light = self._wall = self._wall_pos = None
        self._light_prev_dist = None
        self.light_dist = 99.0
        self.wall_dist = 99.0                   # ⊙окно: МИР — не орган, истину читают пробы
        self.env.reset(seed=self.seed)
        if self._light_dur > 0.0 and self._lights_on:
            self._place_light()
        if self._wall_at is not None:
            self._place_wall(self._wall_at)

    # ── приборы наблюдателя: светофор и стена ────────────────────────────────
    def _place_light(self) -> None:
        """Поставить светофор на полосу ВПЕРЕДИ по маршруту. ⊙ Не на текущую: свет, включённый под
        носом, судить нечем — «подъезд к красному» и есть то, что пробы меряют."""
        from metadrive.component.traffic_light.base_traffic_light import BaseTrafficLight
        nav = self.env.agent.navigation
        lane = (nav.next_ref_lanes or [None])[0] or nav.current_lane
        if lane is None:
            return
        self._light = self.env.engine.spawn_object(BaseTrafficLight, lane=lane)
        self._light_lane = lane
        # ⚠ Координату берём У ПОЛОСЫ, а не у объекта: `light.position` отдавал ОДНО И ТО ЖЕ для всех
        # пяти светофоров (фаза выходила константой 0.5659 — «сдвиг от места», не зависящий от
        # места). Полоса свою геометрию знает, и `PLACE_LONGITUDE` — объявление самого светофора.
        _s = float(getattr(BaseTrafficLight, "PLACE_LONGITUDE", 5.0))
        # ⊗ ЦВЕТ НЕ СБРАСЫВАЕТСЯ ПОСТАНОВКОЙ. Первая версия зажигала каждому новому светофору
        # зелёный, а машина доезжает до следующего быстрее периода — подъезд выходил зелёным ПО
        # ПОСТРОЕНИЮ: 65 зелёных против НУЛЯ красных за пять встреч. Фаза у места своя, а часы общие.
        self._light_s = min(_s, float(lane.length))
        self._light_phase = self._phase_of(lane.position(self._light_s, 0.0))

    def _place_wall(self, at_m: float) -> None:
        """Барьер ПОПЕРЁК дороги на `at_m` метрах пути — структурный тупик: геометрии вперёд нет,
        и выехать можно только задним ходом. ⚠ Это не красный свет: там геометрия открыта, надо
        лишь подождать. Разницу этих двух и меряет `red_wall_field_probe`."""
        from metadrive.component.static_object.traffic_object import TrafficBarrier
        a = self.env.agent
        lane = a.lane
        lon, _lat = lane.local_coordinates(a.position)
        # ⚠ Полоса может быть КОРОЧЕ запрошенного, и первая версия просто упирала стену в её конец:
        # `wall_at=30` давала барьер на пятом метре. Остаток переносится в следующую полосу маршрута —
        # тот же шаг, каким `nav_hint` заглядывает за поворот.
        rest = lon + float(at_m) - lane.length
        if rest > 0.0:
            nxt = (a.navigation.next_ref_lanes or [None])[0]
            if nxt is not None:
                lane = nxt
                lon, at_m = 0.0, min(rest, nxt.length)
        s = min(lon + float(at_m), lane.length)
        pos = lane.position(s, 0.0)
        self._wall = self.env.engine.spawn_object(
            TrafficBarrier, position=pos, heading_theta=lane.heading_theta_at(s), static=True)
        self._wall_pos = np.asarray(pos, dtype=float)

    @staticmethod
    def _phase_of(pos) -> float:
        """Сдвиг фазы светофора ∈ [0,1), ВЫВЕДЕННЫЙ ИЗ ЕГО МЕСТА. У настоящего светофора фаза
        принадлежит перекрёстку, а не тому, кто к нему подъезжает: два перекрёстка не переключаются
        в такт просто потому, что мимо них едет одна машина."""
        x, y = float(pos[0]), float(pos[1])
        return float((math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1.0)

    def _tick_light(self, dt: float) -> None:
        """Цвет живёт на ЧАСАХ МИРА со сдвигом ОТ МЕСТА. ⚠ Таймер — так же, как в песочнице, и по
        той же причине, которую там записали кровью: свет, переключаемый ДИСТАНЦИЕЙ, замерзал
        красным навсегда, стоило полю честно остановить машину перед ним — стоящий не приближается,
        значит и не переключит.

        ⊗ А СДВИГ ОТ МЕСТА УБИРАЕТ ФАЗОВЫЙ ЗАХВАТ, и это не подгонка под пробу. Общий таймер на все
        светофоры давал ровно 0 красных подъездов из 65 при периодах 5, 8 и 13 с — одинаково, то
        есть не биение, а ЗАХВАТ: детерминированный маршрут встречает светофоры через фиксированные
        ~8.4 с, и любой общий период кладёт каждый подъезд в одну точку цикла. Прибор физически не
        мог отчитаться о красном. Своя фаза у каждого места — то, как устроены настоящие светофоры,
        и захвата не остаётся по построению."""
        if self._light is None or self._light_dur <= 0.0:
            return
        # ⊗ СВЕТОФОР ДОЛЖЕН ПОВТОРЯТЬСЯ, иначе подъезд случается РОВНО ОДИН раз за прогон. Первая
        # версия ставила один объект, и пройденный уходил за спину навсегда: `red_light_chain` дал
        # 62 зелёных подъезда и НОЛЬ красных — не потому что субстрат не тормозит, а потому что
        # второй встречи не было вовсе. У песочницы светофор был на кольце и возвращался каждый
        # круг. Пройденный снимается и ставится следующий впереди.
        if self.light_dist >= 99.0 and self._light_prev_dist is not None \
                and self._light_prev_dist < 90.0:
            try:
                self.env.engine.clear_objects([self._light.id])
            except Exception:
                swallowed()
            self._light = None
            self._place_light()
            if self._light is None:
                return
        self._light_t += float(dt)                      # часы МИРА, а не жизнь фонаря
        # Цвет — чистая функция (часы, место): полупериод красный, полупериод зелёный.
        ph = (self._light_t / max(2.0 * self._light_dur, 1e-6) + self._light_phase) % 1.0
        want = "red" if ph >= 0.5 else "green"
        if want != self.light_color:
            (self._light.set_red if want == "red" else self._light.set_green)()
            self.light_color = want
        self.light_dist = self._light_ahead_m()

    def _light_ahead_m(self) -> float:
        """Дальность до светофора ПО МАРШРУТУ, м. 99 = «не впереди по моему пути».

        ⊗ Прежде здесь работал `_dist_to` — полуплоскость по курсу (`fwd > 0`). Померено, к чему это
        привело: один-единственный светофор в точке (15.0, 7.0) давал ПЯТЬ «встреч» за прогон, то
        входя в конус курса на повороте, то выходя из него. Подъездов не было ни одного — были
        повороты рядом с одним и тем же фонарём, и вся статистика «красных против зелёных» считалась
        по геометрическому артефакту. Впереди — это впереди ПО ПУТИ, а не по направлению носа."""
        if self._light_lane is None:
            return 99.0
        a = self.env.agent
        try:
            nav = a.navigation
            lane = nav.current_lane
            lon, _lat = lane.local_coordinates(a.position)
            if lane is self._light_lane:
                d = self._light_s - lon
                return float(d) if d > 0.0 else 99.0
            if self._light_lane in (nav.next_ref_lanes or []):
                return float((lane.length - lon) + self._light_s)
            return 99.0
        except Exception:
            return 99.0

    def _dist_to(self, pos) -> float:
        """Дальность до объекта ВПЕРЕДИ по курсу, м. Позади — «бесконечно далеко»: прибор отвечает
        на «что меня ждёт», и уехавшее не ждёт."""
        if pos is None:
            return 99.0
        a = self.env.agent
        p = np.asarray(pos, dtype=float)[:2] - np.asarray(a.position, dtype=float)[:2]
        h = float(a.heading_theta)
        fwd = p[0] * math.cos(h) + p[1] * math.sin(h)
        return float(math.hypot(p[0], p[1])) if fwd > 0.0 else 99.0

    @property
    def v_design_ms(self) -> float:
        """Расчётный темп мира в М/С — то же число, что в `depth_law`, но в единице, которой можно
        мерить время. Пробам это нужно, чтобы их пороги жили в СЕКУНДАХ: секунда переживает смену
        мира, метр аркадной трассы — нет."""
        return float(V_DESIGN_H) / max(H_PER_M, 1e-9)

    @property
    def route_frac(self) -> float:
        """Доля пройденного маршрута ∈ [0,1] — спрашивается у КАРТЫ, а не считается из метража
        против объявленной длины круга. У песочницы круг был замкнут и длина известна константой
        (`TRACK_LEN`); здесь маршрут свой у каждого эпизода, и знает его навигация."""
        try:
            return float(np.clip(float(self.env.agent.navigation.route_completion), 0.0, 1.0))
        except Exception:
            return 0.0

    def telemetry(self) -> dict:
        return {"speed": self.speed, "car_x": self.car_x, "lap": self.lap,
                "s": self.s, "g_lat": self.g_lat, "g_lon": self.g_lon,
                "offroad": self.offroad, "light_color": self.light_color,
                "fov_deg": self.fov_deg(), "engine": "metadrive"}

    def close(self) -> None:
        global _LIVE
        try:
            self.env.close()
        except Exception:
            swallowed()
        if _LIVE is self:
            _LIVE = None
