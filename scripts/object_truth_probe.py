"""object_truth — ДРОБИТ ЛИ СУБСТРАТ ВЕЩИ И СЛИПАЕТ ЛИ РАЗНЫЕ, судимо ЭТАЛОНОМ ПО ПИКСЕЛЯМ.

⊙⊙ Зачем понадобился. Два вопроса объектного этажа — «перестали дробить или потеряли» и «слиплись ли
разные вещи» — не имели СВОЕЙ мерки: доживаемость и различимость адреса на них не отвечают, а
синтетические сцены для этого органа негодны по устройству (порог границы СУБСТРАТ-ОТНОСИТЕЛЕН, он
калибруется статистикой входа, а у синтетики она произвольна — `occlusion_probe` ошибся пять раз).
Эталон даёт живая CARLA: камера сегментации стоит НА ТОМ ЖЕ ГЛАЗУ, что RGB и глубина, значит разметка
сопоставима попиксельно.

⚠ Глубина подаётся КАНАЛОМ СУБСТРАТА (`carla_host.nearness`), а не метрами: `depths.npy` лежат в
МЕТРАХ с небом 1000, и шесть проб уже подавали орган вывернутым.
⚠ Сегментация зовётся ПРОДАКШЕНОМ (`_segment_objects` с КАДРОМ — граница инвариантна к признаку
только когда кадр передан). Своей копии тракта здесь нет.

## ПРЕ-РЕГИСТРАЦИЯ

  ① НАЙДЕНО — доля эталонных вещей, накрытых хоть одной маской. Отвечает на «потеряли ли».
  ② ДРОБЛЕНИЕ — сколько РАЗНЫХ масок заметно накрывают одну эталонную вещь. 1 = цело.
  ③ IoU С ВЕЩЬЮ — пересечение маски с эталонной вещью, делённое на объединение.
     ⚠⚠ ПОЧЕМУ НЕ «ЧИСТОТА». Чистота по классу ПООЩРЯЕТ ДРОБЛЕНИЕ по построению: половина машины —
     это 100% «машина», и осколок чище целой вещи. Мерено на своей шкуре: замыкание контура подняло
     чистоту 0.696 → 0.826 ровно тем, что резало вещи на куски, и я едва не принял это за успех.
     IoU наказывает ОБЕ стороны — и осколок (мало пересечения), и раздутую маску (много объединения),
     то есть «собрали» и «раздробили» становятся противоположными направлениями одной величины.
     ⊘ Эталонная вещь = связная область одного КЛАССА: экземплярная камера роняет CARLA 0.10, поэтому
     две соседние машины одного класса тут неразличимы. Ограничение названо, а не спрятано.
  ⊙ Эталонной вещью считается связная область одного класса РАЗМЕРОМ ОТ `min_frac` кадра ДО четверти
    кадра: снизу отсекается пыль, сверху — дорога и небо, которые вещами не являются. Таблицы имён
    классов не заводится: она у каждой версии CARLA своя и разъедется молча.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/object_truth_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import label  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

from adapters.phase_visual import set_retina  # noqa: E402
from process.figure_ground import figure as _figure_fg  # noqa: E402
from process.video import _floor_nearness  # noqa: E402
from process.carla_host import nearness  # noqa: E402
from process.video import _segment_objects  # noqa: E402
from process.carla_host import EYE_H_M, v_design_h  # noqa: E402

#: ⊙ 90° — угол, которым снята `media` (`carla_host._CAM_FOV` объявлен внутри захвата, не модулем).
_LAW = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M),
        "eye_h": float(EYE_H_M), "horizon_frac": 0.5, "heading_frac": 0.5}
#: ⊙ ВЗГЛЯД ОБЯЗАТЕЛЕН, иначе судится не тот орган: закон эксцентриситета (и порог обнаружения, и
#: шаг выборки границ) считается ОТ ТОЧКИ ВЗГЛЯДА, и без неё он не действует ВОВСЕ. Запись снята
#: прямо по курсу, поэтому взгляд объявляется центром кадра — тем, что и держал бы глаз вождения.
_GAZE = (0.5, 0.5)

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("TR_N", 60))
MIN_FRAC = 0.006          # тот же пол, что у сегментатора — не своя величина
MAX_FRAC = 0.25           # выше — дорога и небо, они не вещи


def _live_frames(n):
    """ЖИВОЙ МИР СО СТЕРЕО — глубина ЗАРАБАТЫВАЕТСЯ, а не даётся. → (кадр, близость, семантика, закон).

    ⊗⊗⊗⊗ ЗАЧЕМ ОТДЕЛЬНЫЙ РЕЖИМ. Стерео в тракте **opt-in** (`if frame_right is not None`), и у записи
    `carla_truth` второго глаза нет вовсе ⇒ судья кормил тракт ДАРОВОЙ глубиной, у которой
    уверенность канала выходит 0.983 — почти единица. А `figure × conf` живёт РАЗБРОСОМ уверенности
    (мерено: 0.223 у выдумки под бампером против 0.998 у зданий), и на даровой он не судится ВООБЩЕ.
    ⇒ мир поднимается живьём, правый глаз подаётся на каждом толстом тике, `depth=None` — пусть
    орган зарабатывает сам. Истина берётся у мира и ТОЛЬКО как судья.
    ⊙ Ведёт ХАРНЕСС (как в `scene_truth_probe`): маршрут не должен выбирать подсудимое зрение.
    """
    import inspect as _insp

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    w = MetaDriveWorld(lights=[], city=True, seed=int(os.environ.get("OT_SEED", 0)), traffic=0.4)
    st = th = 0.0
    for i in range(n):
        w.step(0.06, steer=st, throttle=th)
        fr = w.render()
        crashed, cspeed, kinds = w.take_hits()
        thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=w.semantic, nav=float(w.nav_hint()),
                  depth_law=w.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                  offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
        if not thin:
            kw["frame_right"] = w.render_right()
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
        st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0))
        th = float(os.environ.get("OT_THR", 0.3))
        if thin or w.semantic is None or i < 8:
            continue
        yield rt, np.asarray(fr), np.asarray(w.depth, float), np.asarray(w.semantic), dict(w.depth_law())


def _recorded_frames(n):
    """ЗАПИСЬ. ⭐ ЕСЛИ У НЕЁ ЕСТЬ ВТОРОЙ ГЛАЗ — ГЛУБИНУ ЗАРАБАТЫВАЕТ ОРГАН, а не берёт даровой.

    ⊗⊗⊗⊗ СТЕРЕО-ЭТАЛОН УЖЕ БЫЛ ЗАПИСАН, А СУДЬЯ ИМ НЕ ПОЛЬЗОВАЛСЯ. Проверено по `media/`:
    `carla_truth_stereo` и `carla_truth_epic` несут И правый глаз, И семантику, а проба брала
    `carla_truth`, где правого глаза нет ⇒ кормила тракт ДАРОВОЙ глубиной, у которой уверенность
    канала 0.983 — и `figure × conf` на ней не судится вовсе.
    ⚠⚠ И ОДНА ВЕЛИЧИНА ДЕЛАЛА ЗДЕСЬ ДВЕ РАБОТЫ: даровая глубина шла И на вход органу, И судьёй для
    полос дальности. Первое — ошибка (дом: «даровая ПЕРЕВОРАЧИВАЕТ вердикты»), второе — законно
    («даровая есть ЭТАЛОН МИРА, а не восприятие»). Теперь врозь: на вход идёт пара глаз, судьёй
    остаётся даровая."""
    import inspect as _insp

    from api.runtime import Runtime
    from process.carla_host import nearness as _nr

    fp = os.path.join(DATA, "frames.npy")
    sp = os.path.join(DATA, "semantic.npy")
    dp = os.path.join(DATA, "depths.npy")
    if not all(os.path.exists(x) for x in (fp, sp, dp)):
        print(f"  [SKIP] нужен захват с семантикой в {DATA} "
              f"(CAP_SEMANTIC=1 у `carla_drive_route_capture`)")
        return
    frames = np.load(fp, mmap_mode="r")
    sems = np.load(sp, mmap_mode="r")
    deps = np.load(dp, mmap_mode="r")
    rp = os.path.join(DATA, "frames_right.npy")
    rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
    globals()["_DEPTH_KIND"] = "ЗАРАБОТАННАЯ парой" if rights is not None else "ДАРОВАЯ"
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    for i in range(min(n, len(frames))):
        d = _nr(np.asarray(deps[i], dtype=float))       # ⊙ ТОЛЬКО судья, не вход
        kw = dict(depth=(None if rights is not None else d), depth_law=_LAW,
                  skip_recall=True, dt=0.06, thin=False)
        if rights is not None and i < len(rights):
            kw["frame_right"] = np.asarray(rights[i])
        rt.feed_video_frame(np.asarray(frames[i]), **{k: v for k, v in kw.items() if k in acc})
        yield rt, np.asarray(frames[i]), d, np.asarray(sems[i]), _LAW


def main() -> int:
    # ⊙ ОДИН ЦИКЛ ПОДСЧЁТА НА ОБА ИСТОЧНИКА — вторая копия машинерии была бы тем самым дублем,
    # который этот же прибор и ловит. Различаются источники только тем, ЧЕМ кормят тракт.
    _live = os.environ.get("OT_LIVE", "0") == "1"
    src = _live_frames(N) if _live else _recorded_frames(N)
    n = 0

    # ⭐⭐⭐⭐⭐ СУДЬЯ ИДЁТ ЖИВЫМ ТРАКТОМ, А НЕ ТОНКОЙ ОБЁРТКОЙ. Мерено 08-17: у объектного этажа
    # ДВА живых пути, и они кормятся РАЗНЫМ.
    #   ездовой (`video`)      сцена получает `conf` · `noise` · `img` · проезд, и очертания ей
    #                          перезаписывает поле — С ДОСТРОЕННЫМ НИЗОМ (`extend_by_look`);
    #   восприятия (обёртка)   строит СВОЮ `Scene` всего из `near` ⊕ `floor`.
    # На втором `conf` вырождается в ЕДИНИЦУ по построению, значит `figure × conf ≡ figure` — ровно
    # то состояние, которое роадмап числит причиной сварки соседних вещей, — и достройки низа там
    # нет вовсе. Судить предмет по нему значит судить путь, которым вождение не идёт.
    # ⊙ Поэтому кадры прогоняются через `feed_video_frame`, а маски берутся у того, кто их и
    # предъявляет вождению (`_last_masks`).
    # ⚠⚠ ЕДИНИЦА СВИДЕТЕЛЬСТВА НАЗЫВАЕТСЯ ВСЛУХ: у записи второго глаза нет, глубина даровая, и
    # уверенность канала печатается ниже. Если она вышла единицей — `figure × conf` на этих данных
    # НЕ СУДИТСЯ вовсе, и это надо видеть, а не выводить из молчания. Живой режим (`OT_LIVE=1`)
    # заводится ровно ради этого: там пара глаз есть, и уверенность ЗАРАБАТЫВАЕТСЯ.
    _conf_seen: list = []

    found = gt_total = 0
    drop_flat = 0            # ⑨ вещи, лежащие НА полу: глубина их не отделяет по построению
    by: list = []            # (найдено, размер px, близость)
    gap: list = []           # ⑨ (найдено, близость, зазор вещи над полом в долях)
    frag: list = []
    pure_hit = pure_tot = 0
    per_mask: list = []
    ious: list = []
    ratio: list = []      # площадь лучшей маски ÷ площадь вещи
    masks_per = []
    miss_floor = miss_n = 0
    weld: list = []          # (доля РАЗРЫВА на шве, доля разрыва в маске вообще) — различитель сварки
    nores: list = []        # (выше горизонта?, близость измерена?) у «нет ответа»
    why: list = []           # диагноз промаха у ЖИВОЙ сцены: 0 нет ответа · 1 пол · 2 нет области · 3 область есть
    miss_cls: list = []      # (класс эталона, близость) у потерянной вещи — ЧЕМ она была
    drop_ground = drop_sky = 0   # ⊙ сколько «вещей» отброшено как ЗЕМЛЯ и как НЕБО — печатается
    for rt, fr_raw, d, sem, _lw in src:
        n += 1
        fr = np.asarray(fr_raw, dtype=float)
        set_retina(fr.shape[1])
        _vs = getattr(rt, "_video_stream", None)
        ms = [np.asarray(m, dtype=bool) for m in (getattr(_vs, "_last_masks", None) or [])]
        _scn = getattr(_vs, "_scene", None)
        if _scn is not None and getattr(_scn, "conf", None) is not None:
            _conf_seen.append(float(np.nanmean(_scn.conf)))
        if not len(ms) and _scn is None:
            continue
        # ⊙ ПОЛ, КАКИМ ЕГО ВИДИТ ОРГАН — тем же вызовом, что и сегментатор внутри себя. Нужен, чтобы
        # спросить: не вычёркивает ли ЧИСТО ГЛУБИННАЯ проверка «фигура или пол» то, что граница,
        # инвариантная к признаку, нашла. Машина впереди стоит на дальности дороги под собой.
        # ⊗ `ground_domain` снесён 08-14: «что тут пол» отвечает `figure` — тем же органом, что
        # внутри сегментатора, и тем же вопросом (ход, а не значение).
        _flprof = _floor_nearness(d.shape[0], d.shape[1], _lw)
        _fg = _figure_fg(d, _flprof,
                         float(np.median(np.abs(np.diff(d, axis=0)))) or 1e-3)
        _floor = np.isfinite(_fg) & (_fg <= 0.5)
        # ⭐⭐⭐⭐ И ОТДЕЛЬНО — ЧТО ГОВОРИТ САМА ЖИВАЯ СЦЕНА НА МЕСТЕ ПОТЕРЯННОЙ ВЕЩИ. Строка выше
        # считает пол СВОЕЙ копией органа и потому отвечает на вопрос «мог ли он её вычеркнуть», а не
        # «вычеркнул ли». А диагнозов у промаха ЧЕТЫРЕ, и лечатся они РАЗНЫМ:
        #   `figure` = NaN            — вопрос не имел ответа (канал молчит) ⇒ лечится каналом;
        #   `figure` мала            — орган РЕШИЛ, что это пол ⇒ лечится достройкой низа ВИДОМ;
        #   `figure` велика, области нет — притязание есть, связность не собралась ⇒ порог/связность;
        #   область ЕСТЬ, но маска мимо — собралась и не покрыла ⇒ дело в границе, а не в поиске.
        # ⚠ Один ответ «84% под полом» склеивает первые два, а это РАЗНЫЕ починки.
        # ⊙ РАЗРЫВ ПОДНИМАЕТСЯ В ПИКСЕЛИ ТЕМ ЖЕ ПЕРЕВОДОМ, ЧТО И МАСКИ — иначе сравнивались бы
        # две разные сетки, и «шов совпал с разрывом» было бы про выборку, а не про мир.
        _edge_px = None
        if _scn is not None and getattr(_scn, "edge", None) is not None:
            from process.video import _mask_to_pixels as _m2p
            try:
                _edge_px = np.asarray(_m2p(np.asarray(_scn.edge, bool), _lw,
                                           _scn.th_y, _scn.th_x, sem.shape[:2]), bool)
            except Exception:
                _edge_px = None
        _sfig = None if _scn is None else getattr(_scn, "figure", None)
        _sreg = None if _scn is None else getattr(_scn, "regions", None)
        _sth_y = None if _scn is None else getattr(_scn, "th_y", None)
        _sth_x = None if _scn is None else getattr(_scn, "th_x", None)
        masks_per.append(len(ms))
        # ⊗⊗⊗⊗ ЭТАЛОН СЧИТАЛ ВЕЩАМИ ЗЕМЛЮ И НЕБО, И ЭТО ПЕРЕВОРАЧИВАЛО ВЕСЬ ВЫВОД. Он брал связные
        # области КАЖДОГО семантического класса, а мерено 08-17 на самих данных:
        #     класс дороги  40.3% кадра · медиана строки 0.78 · близость 4.84
        #     небо           6.8% кадра · медиана строки 0.09 · дальность 1000 («нет геометрии»)
        # ⇒ в ближней полосе 87% «потерянных вещей» были САМОЙ ДОРОГОЙ, в дальней 65% — НЕБОМ, и
        # «ближнее не находится ВОВСЕ (0.0%)» читалось как дефект глаза. Субстрат зовёт их полом и
        # ПРАВ. Это тот же класс, что уже ловили: прибор штрафовал глаз за то, чего он видеть не
        # должен («90% эталонных областей за пределом разрешимости», `vision-pipeline` §1quater).
        # ⊙⊙ ИСКЛЮЧЕНИЕ ВЫВОДИТСЯ ИЗ МИРА, А НЕ ИЗ СПИСКА НОМЕРОВ. Номера классов принадлежат
        # песочнице, и вписать их сюда значило бы завести магическую константу чужого мира:
        #   · НЕБО — там, где мир объявил СВОЙ потолок дальности, то есть геометрии нет вовсе;
        #   · ПОВЕРХНОСТЬ ПОД КОЛЁСАМИ — класс пикселя у САМОГО НИЗА по центру. Та же опора, что у
        #     `_look_unlike` («под бампером — это под телом»), и она переживает смену мира.
        # ⊙ НЕБО — ТАМ, ГДЕ БЛИЗОСТИ НЕТ ВОВСЕ (мир объявил свой дальний предел). Величина берётся
        # в БЛИЗОСТИ, а не в метрах: тогда правило одно на запись и на живой мир, у которых шкалы
        # исходно разные, — и не приходится знать, чем именно источник кодирует «геометрии нет».
        _sky_lo = 0.05 * float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
        _drive_cl = int(np.median(sem[-4:, sem.shape[1] // 2 - 8:sem.shape[1] // 2 + 8]))
        lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
        for cl in np.unique(sem):
            lb, k = label(sem == cl)
            if k == 0:
                continue
            sz = np.bincount(lb.ravel())
            for j in range(1, k + 1):
                if not (lo <= sz[j] <= hi):
                    continue
                reg = lb == j
                # ⊙ Небо и поверхность под колёсами вещами не являются — они ОТСЧЁТ, а не предмет.
                if int(cl) == _drive_cl or float(np.median(d[reg])) <= _sky_lo:
                    drop_ground += int(cl) == _drive_cl
                    drop_sky += int(cl) != _drive_cl
                    continue
                # ⊗⊗⊗⊗ И ТРЕТИЙ РОД, КОТОРЫЙ ЭТАЛОН СЧИТАЛ ВЕЩЬЮ, А ГЛУБИНА НЕ ВИДИТ ПО ПОСТРОЕНИЮ:
                # ПЛОСКОЕ НА ЗЕМЛЕ — разметка, люк, бордюрная краска. У такой вещи близость РАВНА
                # близости пола в тех же строках, значит разность тождественно ноль и `figure` обязана
                # звать её полом. Мерено 08-18 (⑨): в ближней полосе зазор |n_вещь − n_пол|/n_пол имеет
                # медиану **0.4%**, и у **100%** из 121 вещи он меньше 5% — то есть вся ближняя полоса
                # эталона состоит из плоского. Пока они внутри, «найдено 6.9%» есть свойство ЭТАЛОНА.
                # ⊙ Тот же класс, что уже сняли здесь дважды (земля · небо): прибор штрафовал глаз за
                # то, чего он видеть не может. ⚠ Вопрос «что там нарисовано» законен — но он к ВИДУ
                # (`unlike`), а не к дальности, и судить его надо отдельной пробой.
                # ⚠ Только НИЖЕ горизонта: выше пол лежит на бесконечности, близость его ~0, и
                # относительный зазор там не определён.
                _rw = np.where(reg.any(axis=1))[0]
                _nf0 = (float(np.median(np.asarray(_flprof, float).reshape(-1)[_rw]))
                        if _rw.size and _flprof is not None else 0.0)
                if _nf0 > 1e-3 and abs(float(np.median(d[reg])) - _nf0) / _nf0 < 0.05:
                    drop_flat += 1
                    continue
                gt_total += 1
                touch = [m for m in ms if int((m & reg).sum()) > 0.25 * sz[j]]
                if touch:
                    found += 1
                # ⊙ IoU берётся у ЛУЧШЕЙ маски: вопрос «есть ли у этой вещи своя маска», а не
                # «насколько хороши все». Не найдено ⇒ 0, и это честный ноль, а не пропуск.
                _best, _bi = 0.0, None
                for m in ms:
                    _v = int((m & reg).sum()) / max(int((m | reg).sum()), 1)
                    if _v > _best:
                        _best, _bi = _v, m
                ious.append(_best)
                # ⊙ И ЧЕМ ИМЕННО промахивается лучшая маска: она БОЛЬШЕ вещи или МЕНЬШЕ? Без этого
                # «IoU 0.03» одинаково читается как «накрыли полсцены» и как «нашли осколок», а это
                # противоположные болезни с противоположным лечением.
                if _bi is not None:
                    ratio.append(int(_bi.sum()) / max(int(sz[j]), 1))
                    # ⭐⭐⭐⭐⭐ РАЗЛИЧИТЕЛЬ ДВУХ ФИЗИК СВАРКИ, И ОН РЕШАЕТ, ЧТО ЧИНИТЬ.
                    # Сварка есть маска, накрывшая ЧУЖОЕ сверх своей вещи. Вопрос ровно один:
                    #   ЕСТЬ ли на шве РАЗРЫВ, который разметка проигнорировала ⇒ виноват не порог,
                    #     а то, что второй голос (`edge`) не читается ростом области;
                    #   НЕТ ⇒ границы нет в данных, и лечится это разрешением, а не связностью.
                    # ⊙ Сравнивается с БАЗОВОЙ долей разрыва в той же маске — иначе «на шве есть
                    # разрыв» ничего не значит: разрывов может быть много везде.
                    if _edge_px is not None and int(_bi.sum()) >= 3 * int(sz[j]):
                        from scipy.ndimage import binary_dilation as _bd
                        _extra = _bi & ~reg
                        _seam = _bd(reg, iterations=2) & _extra
                        if _seam.sum() >= 20 and _extra.sum() >= 20:
                            weld.append((float(_edge_px[_seam].mean()),
                                         float(_edge_px[_bi].mean())))
                frag.append(len(touch))
                by.append((1 if touch else 0, int(sz[j]), float(np.median(d[reg]))))
                # ⑨ ЛЕЖИТ ЛИ ВЕЩЬ НА ПОЛУ ПО ГЕОМЕТРИИ (пре-регистрация 08-18, ДО прогона).
                # Вопрос ветки: ближняя полоса находится в 6.9%, и 63.5% потерь — «орган решил, что
                # это пол». Прежде чем чинить орган, надо знать, ПРАВ ЛИ он: у вещи, лежащей НА
                # земле (разметка, бордюр, люк), близость СОВПАДАЕТ с полом по построению, и никакая
                # глубина её не отделит — отвечать обязан ВИД. Мера — истина мира против профиля
                # пола в тех же строках: |n_вещь − n_пол| / n_пол.
                # ⑨ ожидание: если у большинства ближних потерянных зазор < 5%, ветка «чинить
                # глубину» ЗАКРЫТА и вопрос уходит к виду; если зазор велик — вещь торчит, и молчит
                # именно орган.
                # ⚠ ТОЛЬКО НИЖЕ ГОРИЗОНТА: выше пол лежит на бесконечности, его близость ~0, и
                # относительный зазор там не определён — первая редакция печатала по всей выборке
                # медиану 7.6e8%, то есть делила на ноль и звала это величиной.
                _rows = np.where(reg.any(axis=1))[0]
                if _rows.size and _flprof is not None:
                    _nf = float(np.median(np.asarray(_flprof, float).reshape(-1)[_rows]))
                    if _nf > 1e-3:
                        _nt = float(np.median(d[reg]))
                        gap.append((1 if touch else 0, _nt, abs(_nt - _nf) / _nf))
                if not touch:
                    miss_n += 1
                    if float(_floor[reg].mean()) > 0.5:
                        miss_floor += 1
                    # ⊙ Центр вещи переводится в НАПРАВЛЕНИЕ той же формулой, которой сцена берёт
                    # данные (`x = f·tanθ` вокруг точки схода), и у сцены спрашивается её клетка.
                    if _sfig is not None and _sth_y is not None:
                        _ys, _xs = np.nonzero(reg)
                        _f = 0.5 * reg.shape[1] / max(np.tan(np.radians(_lw["fov_deg"]) * 0.5), 1e-9)
                        _thy = np.arctan((_ys.mean() - float(_lw.get("horizon_frac", 0.5)) * reg.shape[0]) / _f)
                        _thx = np.arctan((_xs.mean() - 0.5 * reg.shape[1]) / _f)
                        _r = int(np.argmin(np.abs(np.asarray(_sth_y) - _thy)))
                        _c = int(np.argmin(np.abs(np.asarray(_sth_x) - _thx)))
                        _v = float(np.asarray(_sfig)[_r, _c])
                        _lb = (0 if _sreg is None else int(np.asarray(_sreg)[_r, _c]))
                        why.append(0 if not np.isfinite(_v) else
                                   (1 if _v <= 0.5 else (2 if _lb == 0 else 3)))
                        # ⊙⊙ У «НЕТ ОТВЕТА» ДВА ИСТОЧНИКА ВНУТРИ `figure`, И ЛЕЧАТСЯ ОНИ РАЗНЫМ:
                        #   ВЫШЕ ГОРИЗОНТА — пол на бесконечности, и `nan` значит «канал не измерил
                        #     здесь НИЧЕГО» ⇒ вопрос к дальности, а не к критерию;
                        #   НИЖЕ — ход пола не поднялся над шумом за `max_k` строк ⇒ вопрос к ШУМУ
                        #     канала, то есть к тому, чем взвешена его уверенность.
                        # Один процент на оба склеивает две починки в одну несуществующую.
                        if not np.isfinite(_v):
                            nores.append((1 if _thy <= 0.0 else 0,
                                          1 if np.isfinite(np.asarray(_scn.near)[_r, _c]) else 0))
                    # ⚠⚠ ЧЕМ ВЕЩЬ ЯВЛЯЕТСЯ ПО КЛАССУ — ОБЯЗАТЕЛЬНО, ИНАЧЕ СУДИМ ЧУЖИМ ОПРЕДЕЛЕНИЕМ
                    # ПРЕДМЕТА. Эталон берёт связные области КАЖДОГО семантического класса, и в
                    # ближней полосе ими вполне может оказаться САМА ЗЕМЛЯ — тогда «орган решил, что
                    # это пол» есть его ПРАВОТА, а не промах, и 0.0% находимости вблизи означало бы
                    # дефект ПРИБОРА. Дом ловил этот класс: «маски против фигуры-фона расходятся
                    # вдвое даже на идеальных данных».
                    miss_cls.append((int(cl), float(np.median(d[reg]))))
        for m in ms:
            if not m.any():
                continue
            v = sem[m].ravel()
            pure_hit += int(np.bincount(v).max())
            pure_tot += int(v.size)
            per_mask.append(float(np.bincount(v).max()) / float(v.size))

    print()
    _cm = float(np.mean(_conf_seen)) if _conf_seen else float("nan")
    # ⚠ ЧЬЯ ГЛУБИНА — ЧАСТЬ ВЕРДИКТА, И ЯРЛЫК ОБЯЗАН ЕЙ СООТВЕТСТВОВАТЬ. Шапка печатала «даровая»
    # безусловно и соврала бы ровно там, где запись несёт второй глаз.
    print(f"{'ЖИВОЙ МИР ⊕ СТЕРЕО' if _live else os.path.basename(DATA)} · кадров {n} · "
          f"глубина {'ЗАРАБОТАННАЯ парой' if _live else globals().get('_DEPTH_KIND', '?')} · "
          f"масок на кадр медиана {int(np.median(masks_per)) if masks_per else 0}")
    # ⚠ ЕДИНИЦА СВИДЕТЕЛЬСТВА — ЧАСТЬ РЕЗУЛЬТАТА. Уверенность канала печатается всегда: если она
    # вышла единицей, `figure × conf` вырождается в `figure`, и правку про их произведение на этих
    # данных судить НЕЛЬЗЯ — молчание об этом читалось бы как «правка не помогла».
    print(f"путь ЖИВОЙ (`feed_video_frame` → `_last_masks`) · уверенность канала {_cm:.3f}"
          + ("   ⚠ ЕДИНИЦА ⇒ `figure × conf` здесь НЕ СУДИТСЯ" if _cm > 0.999 else ""))
    print()
    print(f"⊙ ЭТАЛОН ОЧИЩЕН: отброшено как ЗЕМЛЯ {drop_ground} · как НЕБО {drop_sky} · как ПЛОСКОЕ НА ЗЕМЛЕ {drop_flat} "
          f"(оба выведены из мира: класс под бампером · потолок дальности)")
    print(f"① НАЙДЕНО: {found}/{gt_total} эталонных вещей = {found/max(gt_total,1):.1%}")
    if frag:
        f = np.asarray(frag)
        print(f"② ДРОБЛЕНИЕ: не найдено {int((f == 0).sum())} · одной маской {int((f == 1).sum())} · "
              f"двумя+ {int((f >= 2).sum())}  (из {len(f)})")
        seen_f = f[f >= 1]
        if seen_f.size:
            print(f"   из НАЙДЕННЫХ цело {int((seen_f == 1).sum())}/{seen_f.size} = "
                  f"{(seen_f == 1).mean():.1%}")
    if by:
        b = np.asarray(by, dtype=float)
        # ⊙ Корзины по КВАРТИЛЯМ самой выборки, а не по назначенным числам: у размера и близости
        # тут своя шкала, и порог с потолка сделал бы вывод свойством порога.
        for col, nm, unit in ((1, "РАЗМЕР", "px"), (2, "БЛИЗОСТЬ", "")):
            q1, q2, q3 = (float(np.percentile(b[:, col], p_)) for p_ in (25, 50, 75))
            print()
            print(f"   найдено по корзинам {nm}:")
            edges = [(-np.inf, q1), (q1, q2), (q2, q3), (q3, np.inf)]
            names = [f"< {q1:.0f}{unit}", f"{q1:.0f}–{q2:.0f}", f"{q2:.0f}–{q3:.0f}", f"> {q3:.0f}"]
            for (lo_, hi_), nmb in zip(edges, names):
                sel = (b[:, col] > lo_) & (b[:, col] <= hi_)
                if sel.sum():
                    print(f"      {nmb:>14}  {b[sel, 0].mean():5.1%}   (n={int(sel.sum())})")
    if gap:
        _g = np.asarray(gap, dtype=float)
        _near_sel = _g[:, 1] > 14.0                    # та же ближняя корзина, что в ① по близости
        print()
        print("  ⑨ ЛЕЖИТ ЛИ ВЕЩЬ НА ПОЛУ ПО ГЕОМЕТРИИ (зазор |n_вещь − n_пол| / n_пол)")
        for _nm, _sel in (("вся выборка НИЖЕ горизонта", np.ones(len(_g), bool)),
                          ("БЛИЖНЯЯ полоса (близость > 14)", _near_sel),
                          ("  из неё НЕ найденные", _near_sel & (_g[:, 0] < 0.5)),
                          ("  из неё найденные", _near_sel & (_g[:, 0] > 0.5))):
            if _sel.sum() >= 5:
                _v = _g[_sel, 2]
                print(f"     {_nm:<32} медиана {np.median(_v):6.1%} · доля <5% "
                      f"{float((_v < 0.05).mean()):5.0%} · n={int(_sel.sum())}")
    if miss_n:
        print()
        print(f"   ⊙ из НЕ найденных {miss_n}: лежат под ПОЛОМ (вычеркнуты глубинной проверкой) "
              f"{miss_floor} = {miss_floor/miss_n:.0%}")
        if why:
            _w = np.asarray(why)
            print(f"   ⊙⊙ ЧТО ГОВОРИТ ЖИВАЯ СЦЕНА в центре потерянной вещи ({_w.size}):")
            for _k, _nm in ((0, "`figure` НЕТ ОТВЕТА (канал молчит)"),
                            (1, "`figure` мала — орган РЕШИЛ «это пол»"),
                            (2, "притязание есть, ОБЛАСТЬ не собралась"),
                            (3, "область ЕСТЬ, а маска мимо")):
                print(f"        {_nm:<42} {(_w == _k).mean():5.1%}")
            if nores:
                _nr_ = np.asarray(nores, dtype=float)
                print(f"        ⤷ из «НЕТ ОТВЕТА» ({len(nores)}): выше горизонта "
                      f"{_nr_[:, 0].mean():.0%} · близость ИЗМЕРЕНА в {_nr_[:, 1].mean():.0%} "
                      f"⇒ {'молчит ДАЛЬНОСТЬ' if _nr_[:, 1].mean() < 0.5 else 'дальность ЕСТЬ, молчит КРИТЕРИЙ'}")
    if weld:
        # ⭐ РАЗЛИЧИТЕЛЬ ДВУХ ФИЗИК СВАРКИ: сравнение доли разрыва НА ШВЕ с базовой долей
        # разрыва в той же маске. Без базы «на шве есть разрыв» не значит ничего.
        _w2 = np.asarray(weld, dtype=float)
        print()
        print(f"③bis РАЗЛИЧИТЕЛЬ СВАРКИ (маски крупнее вещи втрое, n={len(weld)}):")
        print(f"     доля РАЗРЫВА на шве      {_w2[:, 0].mean():.3f}")
        print(f"     доля разрыва в маске     {_w2[:, 1].mean():.3f}")
        _r = _w2[:, 0].mean() / max(_w2[:, 1].mean(), 1e-9)
        print(f"     отношение                {_r:.2f}  ⇒ "
              + ("РАЗРЫВ НА ШВЕ ЕСТЬ и разметка его ИГНОРИРУЕТ"
                 if _r > 1.3 else "границы на шве НЕТ — дело не в связности"))
    if miss_cls:
            _mc = np.asarray(miss_cls, dtype=float)
            print(f"   ⊙⊙ ЧЕМ БЫЛА потерянная вещь — КЛАСС эталона (близость < 9 = ДАЛЬ, > 14 = БЛИЗЬ):")
            for _nmb, _sel in (("ДАЛЬ  ", _mc[:, 1] < 9.0), ("БЛИЗЬ ", _mc[:, 1] > 14.0)):
                if not _sel.sum():
                    continue
                _cl, _cn = np.unique(_mc[_sel, 0].astype(int), return_counts=True)
                _top = sorted(zip(_cl.tolist(), _cn.tolist()), key=lambda t: -t[1])[:4]
                _s = " · ".join(f"класс {c}: {k} ({k / _sel.sum():.0%})" for c, k in _top)
                print(f"        {_nmb} n={int(_sel.sum()):4d}  {_s}")
    print()
    print(f"③ ЧИСТОТА МАСКИ (пулом по пикселям): {pure_hit}/{pure_tot} = "
          f"{pure_hit/max(pure_tot,1):.3f}   ⇐ 1.000 = маски не слипают классы")
    if per_mask:
        pm = np.asarray(per_mask)
        # ⚠ ПУЛОВАЯ ЧИСТОТА СМЕШИВАЕТ ДВА СОБЫТИЯ: «масок стало больше» и «маски стали грязнее».
        # По маскам они расходятся: медиана говорит о качестве ОДНОЙ маски, доля чистых — сколько
        # их вообще годится в вещь.
        print(f"   по МАСКАМ: медиана {np.median(pm):.3f} · чистых (>0.8) {float((pm>0.8).mean()):.0%}"
              f" · масок всего {len(pm)}")
    if ious:
        iv = np.asarray(ious)
        print()
        print(f"③ IoU С ВЕЩЬЮ: медиана {np.median(iv):.3f} · среднее {iv.mean():.3f} · "
              f"вещей с IoU>0.5 {float((iv > 0.5).mean()):.1%}")
        if ratio:
            rt_ = np.asarray(ratio)
            print(f"   лучшая маска ÷ вещь: медиана {np.median(rt_):.2f} · "
                  f"мельче вещи {float((rt_ < 0.7).mean()):.0%} · крупнее втрое {float((rt_ > 3).mean()):.0%}")
        print("   ⊙ Осколок и раздутая маска штрафуются ОДИНАКОВО — в этом и смысл против чистоты.")
    print()
    print("⊙ ① и ③ читать ВМЕСТЕ: найти всё можно одной маской во весь кадр, и чистота это поймает.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
