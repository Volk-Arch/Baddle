"""object_persistence_probe — почему предмет не доживает до следующего кадра.

Под картой обнаружился рассыпанный вход (07-29): предметов в кадре 1-2, 10% кадров пусты, и в 37%
кадров с предыдущим кадром не совпадает НИ ОДИН предмет — при шаге записи около метра. Место есть
«компания, которую вещь держит»; при такой компании окно копит случайную выборку, а не состав.

Потеря может случиться на четырёх разных шагах, и это ЧЕТЫРЕ РАЗНЫЕ болезни:
  ① **не найдено** — сегментатор не выделил пятно (тогда чинить нечего выше);
  ② **гейт неизменности** — кадр признан статичным и не обрабатывался вовсе (`static`);
  ③ **найдено, но не узнано** — пятно есть, а идентичность рождается заново каждый кадр
     (`known=False` у почти всех) ⇒ болезнь та же, что была у места: пересчёт с нуля;
  ④ **адрес уплыл** — адрес считается как остаток против бегущего среднего `_object_facet_weather`;
     если среднее дрейфует, адрес ОДНОЙ И ТОЙ ЖЕ вещи дрейфует вместе с ним, и узнавание через
     сотню кадров невозможно по построению.

⊙ Трекер (`process.video.ObjectTracker`) — отдельный орган непрерывности (прототип ЕДЕТ с вещью,
идентичность = непрерывность цепочки), и `see_object` им НЕ пользуется: он живёт в `VideoStream` на
одном фовеальном объекте. Проба меряет, нужен ли он здесь, а не предполагает это.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_persistence_probe.py
     RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/object_persistence_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from utils.determinism import pin  # noqa: E402

pin()

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: «что тут пол» спрашивает `figure`, ожидаемый ход есть ГЕОМЕТРИЯ.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}


def main():
    from api.runtime import Runtime
    import process.video as _pv

    from utils.recording import open_set
    rec = open_set()
    if rec is None:
        print(f"  [SKIP] нет записи в {DATA}")
        return 1
    n = rec.n
    _op = os.environ.get("DEPTH_OP", "").strip().lower()
    _rp = os.path.join(DATA, "frames_right.npy")
    _rgt = np.load(_rp, mmap_mode="r") if (_op and os.path.exists(_rp)) else None
    _lft = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r") if _rgt is not None else None
    if _op and _rgt is None:
        print(f"  [SKIP] для DEPTH_OP={_op} нужен frames_right.npy в {DATA}")
        return 1

    # ⊗⊗⊗⊗ ЗДЕСЬ БЫЛА СВОЯ КОПИЯ ЗАРАБАТЫВАНИЯ ГЛУБИНЫ — вызов `_earned_disparity` со своим
    # `set_optics(fov 90, eye_h 1.5, baseline 0.12)`, то есть со СВОИМИ допущениями об оптике и
    # базе. Два зарабатывающих места есть два набора допущений об ОДНОМ канале ⇒ рано или
    # поздно две правды. Теперь зарабатывает СУБСТРАТ (`_earn_depth`, одно место на весь дом),
    # а проба лишь передаёт пару, если запись её несёт (`feed_kwargs`, гейт `gift_depth_probe`).
    # ⊗ И ручка `DEPTH_OP` снята: выбор больше не за вызывающим — есть пара, значит зарабатываем.

    print(f"кадров {n} · глубина: {_op or 'ДАРОВАЯ (канал субстрата)'}\n")

    # ── ① сколько пятен вообще находится: оборачиваю сегментатор, а не считаю свой ──
    seg_log: list = []
    ground_log: list = []
    _orig_seg = _pv._segment_objects

    # ⚠⚠ КОНТРОЛЬ, без которого «стало лучше» = «масок меньше». `SEG_FRAC=x` выключает полукруг и
    # ставит РАВНОМЕРНЫЙ порог x: с x = продакшенового значения это ветка «до закона», а с x,
    # подобранным на ТО ЖЕ среднее число масок (его печатает `gaze_grain_probe`), — единственный
    # честный соперник закона. Если оба дают одно и то же, закон не про ЛОКАЛЬНОСТЬ, а про объём.
    _uni = os.environ.get("SEG_FRAC")
    print(f"режим: {'РАВНОМЕРНЫЙ порог ' + _uni if _uni else 'ПОЛУКРУГ (порог локален ко взгляду)'}\n")

    def _seg(img, depth=None, *a, **k):
        # ⊗⊗⊗⊗ ВЕТВЬ РАВНОМЕРНОГО ПОРОГА (`SEG_FRAC`) СНЕСЕНА ВМЕСТЕ СО СВОЕЙ РУЧКОЙ. Она была
        # ЕДИНСТВЕННЫМ честным соперником закона зерна и держалась на `_depth_segments(min_frac=…)`.
        # Ручки больше нет: порог ВЫВОДИТСЯ (0.15% кадра, мерено `facet_resolution_probe`), а
        # `_segment_objects` её не принимает — и не должен. ⇒ соперника нет, потому что нет и
        # величины, которой он отличался: подделать её значило бы судить новую физику старым
        # вопросом. Остальные вопросы этой пробы (доживаемость, различимость) живы и мерятся.
        ms = _orig_seg(img, depth, *a, **k)
        seg_log.append(len(ms) if ms else 0)
        # ⑤ ЗДОРОВ ЛИ ДЕТЕКТОР ПОЛА. `_depth_segments` больше не режет по горизонту (07-29: фигура =
        # поверхность, которая НЕ пол, по всему кадру), поэтому прежний вопрос «что отрезано выше
        # y0» отпал. Остался более важный: сам `ground_domain` находит ли пол — он же единственное
        # место, где видно, что орган подан ВЫВЕРНУТЫМ. Считаю ТЕМИ ЖЕ вызовами, что делает орган.
        if depth is not None:
            try:
                from process.figure_ground import floor_of
                d = np.asarray(depth, dtype=float)
                y0, _flm = floor_of(d, _LAW)
                H = d.shape[0]
                below = np.zeros(d.shape, bool); below[y0:] = excess > gate
                whole = excess > gate
                biggest = max((int(np.asarray(m).sum()) for m in ms), default=0) / float(d.size)
                ground_log.append((y0 / max(1, H), float(below.mean()), float(whole.mean()), biggest))
            except Exception:
                pass
        return ms
    _pv._segment_objects = _seg

    rt = Runtime(auto_load=False)
    per_frame: list = []          # (масок, static, узнано, рождено, |окно|, перекрытие с прошлым)
    weather: list = []            # снимки бегущего среднего — дрейфует ли адресная база
    prev_held: set = set()
    held_ids: list = []
    for i in range(n):
        # ⚠⚠ ЧЕРЕЗ ПРОДАКШЕНОВСКИЙ ТРАКТ, а не в обход. Прежде проба звала `see_object` напрямую —
        # тогда ГЛАЗ НЕ ДВИГАЕТСЯ ВОВСЕ, а порог обнаружения теперь ЛОКАЛЕН КО ВЗГЛЯДУ (полукруг).
        # На прямом вызове взгляда нет, закон молчит, и проба судила бы орган с выключенной
        # половиной. `feed_visual_field` ведёт фовею и сам зовёт `see_object`; его результат он
        # наружу не отдаёт, поэтому читаем то, что орган публикует (`_object_last_seen`).
        # ⊙⊙ `DEPTH_OP=block|organ` — та же ручка, что у `facet_resolution`: доживаемость и узнавание
        # надо судить и на ЗАРАБОТАННОЙ глубине, потому что именно там маски менее устойчивы во
        # времени (у органа преемника находят 34% масок против 57% у блок-матчинга), а это и есть
        # вопрос доживаемости. ⚠ Здесь он законен: `feed_visual_field` ВЕДЁТ ФОВЕЮ, а прямой
        # `see_object` глаз не двигает.
        fr = rec.frame(i)
        _fk = {k: v for k, v in rec.feed_kwargs(i).items()
               if k in ('depth', 'frame_right')}
        dp = _fk.get('depth')
        before_seg = len(seg_log)
        res = (rt.feed_visual_field(fr, depth=dp) or {}).get("objects") or {}
        masks = seg_log[-1] if len(seg_log) > before_seg else 0
        seen = res.get("objects") or []
        known = sum(1 for s in seen if s.get("known"))
        held = {s["id"] for s in seen}
        u = len(prev_held | held)
        per_frame.append((masks, bool(res.get("static")), known, len(seen) - known,
                          len(held), (len(prev_held & held) / u) if u else float("nan")))
        held_ids.append(held)
        prev_held = held
        fw = getattr(rt, "_object_facet_weather", None)
        if fw is not None and i % 25 == 0:
            weather.append(np.asarray(fw, dtype=float).copy())
    _pv._segment_objects = _orig_seg

    a = np.asarray([(m, float(s), k, nw, h) for m, s, k, nw, h, _o in per_frame], dtype=float)
    ov = np.asarray([o for *_r, o in per_frame], dtype=float)
    ov = ov[~np.isnan(ov)]
    masks, static, kn, nw, held_n = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    live = static < 0.5                       # кадры, которые ВООБЩЕ обрабатывались

    print("① НАХОДИТ ЛИ СЕГМЕНТАТОР")
    print(f"   масок на кадр: медиана {np.median(masks):.0f} · квартили"
          f" {np.percentile(masks, 25):.0f}/{np.percentile(masks, 75):.0f} · максимум {masks.max():.0f}")
    print(f"   кадров БЕЗ единой маски: {int((masks == 0).sum())} ({(masks == 0).mean():.0%})")

    print("\n② ГЕЙТ НЕИЗМЕННОСТИ")
    print(f"   кадров признано СТАТИЧНЫМИ (не обрабатывались): {int(static.sum())} ({static.mean():.0%})")

    print("\n③ УЗНАЁТ ЛИ — или рождает заново")
    tot_seen = float((kn + nw)[live].sum())
    print(f"   предметов предъявлено за прогон: {tot_seen:.0f} ·"
          f" УЗНАНО {kn[live].sum():.0f} ({kn[live].sum() / max(1.0, tot_seen):.0%}) ·"
          f" РОЖДЕНО заново {nw[live].sum():.0f} ({nw[live].sum() / max(1.0, tot_seen):.0%})")
    print(f"   всего идентичностей заведено: {len(getattr(rt, '_object_protos', None) or {})}")
    print(f"   перекрытие окна с прошлым кадром: медиана {np.median(ov):.2f} ·"
          f" кадров без единого общего предмета {int((ov == 0).sum())} ({(ov == 0).mean():.0%})")
    # ⚠⚠ МЕДИАНА ПЕРЕКРЫТИЯ КВАНТОВАНА И РЕШАТЬ ЕЮ НЕЛЬЗЯ. Предметов в кадре 1-3, поэтому
    # |пересечение| / |объединение| принимает считанные значения (0, 1/3, 2/5, 1/2, 1), и медиана
    # прыгает по решётке: сравнение двух веток даёт «0.33 против 0.50» там, где разница может быть
    # в один предмет на кадр. Величина с разрешением — ДОЛЯ ДОЖИВШИХ, пул по всем событиям:
    # сколько предметов прошлого кадра всё ещё держатся сейчас, делённое на то, сколько их было.
    _surv, _tot = 0, 0
    for _p, _h in zip(held_ids, held_ids[1:]):
        _surv += len(_p & _h)
        _tot += len(_p)
    print(f"   ⭐ ДОЖИЛО до следующего кадра: {_surv}/{_tot} = {_surv / max(1, _tot):.3f}"
          f"  (не квантуется — пул по событиям, а не медиана долей)")
    # ⚠⚠ И ЧИТАТЬ ЕЁ В ОДИНОЧКУ НЕЛЬЗЯ — ОНА ГЕЙМИТСЯ РАЗМЫТИЕМ. Мерено: загруби кадр вдвое, и
    # доживаемость ВЫРАСТЕТ (0.559 → 0.592) — потому что похожие вещи получают один идентификатор,
    # и слипание читается как непрерывность. Это тот же закон, что вылечил фовеальный трекер
    # (`vision-channel` §10ter): ДЛИТЕЛЬНОСТЬ БЕЗ РАЗЛИЧИМОСТИ — НЕ НЕПРЕРЫВНОСТЬ, А СЛИПАНИЕ.
    # ⇒ спутник обязателен: `facet_resolution_probe` на той же ветке печатает, РАЗЛИЧАЕТ ли адрес
    # (сплав−среднее: та же вещь против чужой). Дожило больше, а различает хуже = стало хуже.
    print("   ⚠ читать ВМЕСТЕ с различимостью (`facet_resolution_probe`): рост доживаемости при")
    print("     падении различения адреса — это слипание, а не непрерывность")
    # ⚠ Доля «узнано» вырождена, если масок мало: узнавать нечего. Печатаю рядом, сколько пятен
    # доехало до сравнения — без этого «узнаёт 90%» и «предъявили одно пятно» неразличимы.
    print(f"   пятен доехало до сравнения на кадр (из найденных): медиана"
          f" {np.median((kn + nw)[live]):.0f} при медиане масок {np.median(masks[live]):.0f}")

    print("\n④ ПЛЫВЁТ ЛИ АДРЕСНАЯ БАЗА (`_object_facet_weather`)")
    if len(weather) >= 2:
        w0 = weather[0]
        cs = [float(np.dot(w0, w) / ((np.linalg.norm(w0) * np.linalg.norm(w)) + 1e-9)) for w in weather]
        step = [float(np.dot(weather[j - 1], weather[j])
                      / ((np.linalg.norm(weather[j - 1]) * np.linalg.norm(weather[j])) + 1e-9))
                for j in range(1, len(weather))]
        print(f"   косинус со СТАРТОВЫМ средним: {cs[-1]:.3f} через {25 * (len(weather) - 1)} кадров"
              f" (минимум по пути {min(cs):.3f})")
        print(f"   шаг за 25 кадров: медиана {np.median(step):.4f}")
        print(f"   → {'база СТОИТ — адрес вещи не уплывает от неё' if cs[-1] > 0.95 else 'база ПЛЫВЁТ — адрес одной и той же вещи дрейфует вместе с ней'}")
    else:
        print("   [SKIP] мало снимков")

    if ground_log:
        g = np.asarray(ground_log, dtype=float)
        print("\n⑤ ЗДОРОВ ЛИ ДЕТЕКТОР ПОЛА — и не подан ли орган вывернутым")
        _y0 = np.median(g[:, 0])
        print(f"   горизонт y0 стоит на {_y0:.0%} высоты кадра ·"
              f" масса «торчит над полом» {np.median(g[:, 2]):.1%} кадра")
        # ⚠⚠ ЧТО ЗДЕСЬ НЕЛЬЗЯ ПРОЧИТАТЬ. По `y0` и размеру масок вывернутый канал НЕ ВИДЕН: подай
        # органу метры вместо близости — горизонт, счёт масок и их размеры останутся теми же
        # (400 кадров: y0 29% против 30%, крупнейшая 18.4% против 18.5%). Меняется СОДЕРЖИМОЕ: небо
        # становится ближайшей к бамперу поверхностью и забирает крупнейшую маску себе (91% её
        # пикселей — небо, против 29% на верном канале). ⇒ канал сторожит `utils/recording`, а не
        # этот счёт; здесь он печатается лишь как здоровье самого детектора пола.
        # ⊗ ВЕРДИКТ «СЛИПАНИЕ» СНЯТ — метрика наказывала РАЗМЕР, не спрашивая о верности. Чистый A/B
        # по разрешению глубины (одна запись, `carla_hires`) дал обратное ожидаемому: при ЛУЧШЕМ
        # разрешении крупнейшая маска БОЛЬШЕ (11.3% против 4.6%), пустых кадров вдвое меньше (4%
        # против 10%) — и адрес при этом РАЗЛИЧАЕТ лучше (1.107 против 1.005). Крупная связная
        # область здесь хорошая, а дробность — признак того, что бар разрыва (`медиана + 6·MAD`)
        # субстрат-относителен и на размытом поле опускается быстрее, чем гаснут сами перепады.
        # ⇒ размер печатается как ОПИСАНИЕ; судит различимость (`facet_resolution_probe`).
        print(f"   крупнейшая маска занимает {np.median(g[:, 3]):.1%} кадра (90-й"
              f" {np.percentile(g[:, 3], 90):.1%}) — описание, НЕ приговор: судит различимость адреса")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
