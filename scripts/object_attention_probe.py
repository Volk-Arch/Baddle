"""object_attention_probe — на что объектная половина тратит себя, и чем это МОЖНО двигать.

Заведена под тезис «внимание не имеет ГЛУБИНЫ» (roadmap 07-26). Тезис ОТВЕРГНУТ ею же, а найдено
другое — поэтому файл держит и то, что померено, и то, что померено-и-не-покупается, чтобы никто
не заходил на этот круг заново.

⚠⚠ ГЛАВНОЕ — МОЛЧАЛИВЫЙ СТЫК (07-26). Канал глубины у субстрата — это БЛИЗОСТЬ: `ground_domain`
прямо пишет «sky rows sit at ~0», живой мир конвертирует камеру законом `nearness =
clip(1 − d_m/VIEW_M, 0, 1)·16` (`process.carla_host.nearness`). А `media/*/depths.npy` лежат в
МЕТРАХ с небом = 1000. Шесть проб кормили `see_object` сырым массивом, то есть подавали орган
ВЫВЕРНУТЫМ: небо становилось максимально «торчащим над землёй» — 88% пикселей взятой маски были
небом, 31% масок небо целиком. Отсюда и вывод «мир на дороге тонкий»: слоты предметов уходили в
небо. На верном канале `object_spiral_probe` СВОЙ бар не проходит (64% против 55%±6), а прежний
PASS (57% против 35%) ехал на небе.

⚠ И метрика: модальный id брался как `max(set(cs), key=cs.count)`, а при ничьих обход МНОЖЕСТВА
зависит от хэш-сида процесса — одна и та же ветка давала null 44% и 57%. Тай-брейк детерминирован
здесь и в трёх соседних пробах.

Что меряется (в терминах субстрата — ни метров, ни эталона; узнавание = «тот же участок на другом
круге», метрика `object_spiral_probe` дословно):

  A · на что тратится объектная половина: доля кадра у взятой маски · сколько дальностей слито
      ВНУТРИ неё · попадает ли в неё точка ВЗГЛЯДА.
  B · чем это двигается: фокальная полоса · связь со взглядом · порог «что считать вещью» ·
      АКЦЕНТ ГРАНИ (`_fuse_recognition` beta_s/beta_t).

⊗ ПОМЕРЕНО И НЕ ПОКУПАЕТСЯ — не пере-пробовать:
  · **фокальная полоса по дальности** (рамка «фокусируешься на ближнем и на дальнем»): полоса вокруг
    дальности взгляда не РАЗДЕЛЯЕТ ком, а стирает находки (n 90 → 18-34). Причина в A: взгляд стоит
    в 4.5 собственных разброса от того, что взял орган, и попадает в его маску 2% при площади масок
    2-3% — то есть РОВНО СЛУЧАЙНО. Две половины независимы, и полоса, центрированная на взгляде,
    просто вычитает то, что орган нашёл. (Дальностные веса на взгляд отдельно закрыты 07-20,
    `vision-pipeline.ru.md` §2 — здесь это подтвердилось независимо.)
  · **связь «маска, которую держит взгляд»** — не меняет ничего: масок в кадре 1 (медиана), сортировать
    нечего.
  · **порог «что считать вещью» как рычаг**: смёл 0.05% … 3% (60×) — кривая ПЛОСКАЯ, 4.7-5.5σ везде,
    кроме продакшеновских 0.6% (3.2σ). Проседает не размером: при 0.6% орган сваливает находки в одну
    личность (null 34% → 47%, перемешивание угадывает так же хорошо). Двигать константу бессмысленно.
  · **акцент ГРАНИ вычитанием** (рамка Игоря «при езде текстура не важна, важна геометрия»): в валюте
    исхода — наоборот, и это единственное, что воспроизвелось на ОБОИХ заездах. Убрать фактуру —
    ХУДШАЯ ветка: телепорт +10 п.п. (2.4σ) против +13 у продакшена, честный заезд +14 (7.4σ) против
    +21. ⊙ И это при том, что ВРОЗЬ фактура различает хуже всех (0.42σ против 0.93 у цвета, 0.63
    структуры, 0.61 формы): слабая грань несёт вес В КОНЪЮНКЦИИ — ровно то, что 07-24 дало как «грани
    врозь/sharp +0.479 против усреднённого envelope». Конъюнкция хочет ВСЕ грани.
    ⊗ **И «фактура на ПОЛНОМ весе — рычаг» НЕ воспроизвелось**: на телепорте +23 (5.3σ) против +13,
    на честном заезде +25 (9.8σ) против +21 (11.7σ) — то есть в шуме, а в σ продакшен даже выше.
    Свойство одного капчура; `beta_t` не трогать. ⚠ Урок общий: разница веток тут живёт в единицах σ
    при n≈90-211, поэтому ВЫВОД С ОДНОГО ЗАЕЗДА НЕ ВЫВОД (`OBJ_DATA=carla_drive_route`).
    ⊙ Заодно померено, что телепортированная запись НЕДООЦЕНИВАЕТ орган: тот же продакшен даёт 2.8σ
    на ней и 11.7σ на честном заезде (30% против 9%±2).
  · **однородное как фон** — уже стоит: пиков внимания в небе 40% при 31% площади неба, и 39% из них в
    1 px от линии крыш (силуэт города), глубже 3 px — 27%. В пустое ровное глаз не смотрит. Деление
    приоритета на СВОЁ окружение (divisive-norm) и отклонение-от-окружения не улучшают ничего.

✅ ЧТО ИЗ ЭТОГО ВЫРОСЛО (07-26, коммит «a THING is what stands out»): фактура входила в слияние СЫРОЙ
(0.974 между РАЗНЫМИ предметами — подпись плотного признака), и лечит это не декоррелятор, а тот же
ОСТАТОК, что 07-25 получила половина мест: адрес = грани минус бегущее среднее встреченного. Личности
перестали схлопываться (6 → 22 на телепорте), гейт `object_spiral_probe` снова проходит.
⚠ И это СДВИНУЛО МАСШТАБ: похожесть между предметами упала 0.346 → 0.010, отчего константы ниже по
течению (`object_consequence`: бар 0.45, пол 0.3) оказались в хвосте распределения. Попытка заменить их
собственным распределением ОТВЕРГНУТА стоячим гейтом (`object_consequence_probe`: «облако» и «стол»
получили «остановиться» — пол не пускал лучшего из плохих). Осталось открытым: сколько ДОЛЖНО
наследовать следствие на остаточном адресе — ground truth даст только живой заезд.

⊙ Шов пробы, честно: `_select_gaze` — продакшен-функция, но вызывается без полного тика (`_look_target`
/ `_pace_abs` дефолтны — на телепортированном заезде своей скорости и нет; ряд полосы 0.42 совпадает
с продакшеном, гуляет только боковой снос). Сегментация, слияние граней и узнавание — целиком продакшен.

Needs media/carla_route (frames + depths + poses). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_attention_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}

import process.video as pv  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата, один закон

# Какой заезд мерить: carla_route — телепортированный (4 круга), carla_drive_route — ЧЕСТНЫЙ,
# рулём и на скорости (4 круга, колонка 3 — круг). Вывод, проверенный на одном, обязан
# перепроверяться на другом: n тут ~90 пар, и разница веток живёт в единицах σ.
DATA = os.path.join(_ROOT, "media", os.environ.get("OBJ_DATA", "carla_route"))
_ORIG_SEGMENTS = pv._segment_objects
_ORIG_FUSE = pv._fuse_recognition


def _q(a):
    """Распределение, а не экстремум — медиана и квартили (чек-лист A)."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return "—"
    return f"{np.median(a):.2f} [{np.percentile(a, 25):.2f}…{np.percentile(a, 75):.2f}]"


def _gaze(vs, im, d):
    """Продакшеновский выбор точки взгляда на этом кадре → (gx, gy, fovea-маска)."""
    vs._depth_map = np.asarray(d, dtype=float)
    g = im.mean(2) if im.ndim == 3 else np.asarray(im, dtype=float)
    vs._frames.append(g)
    vs._frames = vs._frames[-vs.activity_window:]
    gx, gy, fov, _g, _H, _W = vs._select_gaze(im)
    return gx, gy, fov


def _spread(d):
    """Собственный разброс близости сцены — РОБАСТНЫЙ и без НЕБА (в этом канале небо = 0, «нет
    отклика», и включать его в масштаб значит мерить сценой то, чего в ней нет)."""
    d = np.asarray(d, dtype=float)
    v = d[d > 0.0]
    if v.size == 0:
        v = d.ravel()
    return float(np.median(np.abs(v - np.median(v))) * 1.4826) + 1e-9


def _fit(d, shape):
    """Глубина в разрешении маски (капчур отдаёт её крупнее кадра)."""
    d = np.asarray(d, dtype=float)
    if d.shape == shape:
        return d
    yi = np.linspace(0, d.shape[0] - 1, shape[0]).astype(int)
    xi = np.linspace(0, d.shape[1] - 1, shape[1]).astype(int)
    return d[np.ix_(yi, xi)]


def _band_mask(d, fov, width):
    """ФОКАЛЬНАЯ ПОЛОСА — что стоит на той же дальности, что и взгляд.

    `width`: None → своя толщина фовеа (разброс глубины ВНУТРИ неё, робастный MAD — «толщина того,
    на что я смотрю», без константы); число → доля собственного разброса сцены (диагностика)."""
    inside = d[fov]
    if inside.size == 0:
        return np.ones(d.shape, bool), 0.0, 0.0
    d0 = float(np.median(inside))
    if width is None:
        w = float(np.median(np.abs(inside - d0))) * 1.4826      # MAD → σ-эквивалент
        w = max(w, 1e-6)
    else:
        w = float(width) * _spread(d)
    return np.abs(d - d0) <= w, d0, w


def _focal_segments(depth, fov, width, min_frac=0.006):
    """Продакшеновская фигура-фон, разрезанная фокальной полосой: маска, которую держит взгляд, и
    фасад за ней перестают быть одним связным комом. Ничего нового не сегментируется."""
    from scipy.ndimage import label
    masks = _ORIG_SEGMENTS(None, depth)
    if not masks:
        return []
    d = _fit(depth, masks[0].shape)
    f = _fit(np.asarray(fov, dtype=float), masks[0].shape) > 0.5
    band, _d0, _w = _band_mask(d, f, width)
    out, min_px = [], max(4, int(min_frac * d.size))
    for m in masks:
        lbl, n = label(m & band)
        if n == 0:
            continue
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        out += [lbl == i for i in range(1, n + 1) if sizes[i] >= min_px]
    return sorted(out, key=lambda mm: -int(mm.sum()))


def agreement(triples):
    """Тот же участок на другом круге → тот же самоучёный id (метрика object_spiral_probe, дословно).

    ⚠ `sorted` в модальном выборе — не украшение: при равном счёте `max(set(...))` берёт то, что
    первым дал ОБХОД МНОЖЕСТВА, а он зависит от хэш-сида процесса. Ничьи здесь часты (у места
    два-три кадра на круг), поэтому одна и та же ветка давала null 44% и 57% в разных запусках —
    и «продакшен в худшей точке» держалось на этом. Тай-брейк сделан детерминированным."""
    by = {}
    for lp, v, cid in triples:
        by.setdefault(v, {}).setdefault(lp, []).append(cid)
    hits = tot = 0
    for v, laps in by.items():
        if len(laps) < 2:
            continue
        modal = {L: max(sorted(set(cs)), key=cs.count) for L, cs in laps.items()}
        ls = sorted(modal)
        for a in range(len(ls)):
            for b in range(a + 1, len(ls)):
                hits += int(modal[ls[a]] == modal[ls[b]])
                tot += 1
    return hits / max(1, tot), tot


def _null(triples, seed=0):
    rng = np.random.default_rng(seed)
    ids = [t[2] for t in triples]
    nulls = [agreement([(t[0], t[1], ids[p]) for t, p in zip(triples, rng.permutation(len(ids)))])[0]
             for _ in range(200)]
    return float(np.mean(nulls)), float(np.std(nulls))


def _by_gaze(masks, gaze):
    """СВЯЗЬ взгляда с объектной половиной — вперёд идёт та маска, которую держит взгляд, а не самая
    большая. Отдельная ветка: выигрыш полосы иначе не отличить от выигрыша самой связи."""
    if not masks:
        return masks
    H, W = masks[0].shape
    gy, gx = float(gaze[1]) * H, float(gaze[0]) * W

    def _d(m):
        ys, xs = np.where(m)
        if not len(xs):
            return 1e9
        if m[int(np.clip(gy, 0, H - 1)), int(np.clip(gx, 0, W - 1))]:
            return 0.0                                   # взгляд ВНУТРИ — ближе некуда
        return float(np.hypot((ys.mean() - gy) / H, (xs.mean() - gx) / W))
    return sorted(masks, key=_d)


def _run(frames, depths, lap, mode, width=None, stats=None, min_frac=None, betas=None):
    """Один заезд объектной половины. `mode`: 'prod' · 'gaze' · 'band' · 'band+gaze' · 'gate' · 'facet'.

    'gate' — БАЛАНС ДЕТАЛЕЙ (рамка Игоря 07-26: «где-то баланс между деталями и отсутствием деталей;
    слишком много предметов тоже шум»). Порог «что вообще считать вещью» в продакшене = 0.6% кадра;
    здесь он сдвигается, и вопрос задаётся в валюте субстрата: узнаётся ли вещь на другом круге.

    'facet' — АКЦЕНТ ГРАНИ (рамка Игоря 07-26: «объект это chunk of chunks, а внимание — акцент на
    одном из того, что ложится в чанк: форма, текстура, расположение. При езде текстура не важна,
    важны расположение и форма»). Акцент в коде УЖЕ есть, но константой: `_fuse_recognition(...,
    beta_s=0.6, beta_t=0.6)` — структура и фактура «уточняют» одинаково всегда. `betas` двигает их."""
    from api.runtime import Runtime
    from process.video import VideoStream
    rt = Runtime(auto_load=False)
    vs = VideoStream(rt)
    holder = {}
    if mode == "facet":
        bs, bt = betas

        def _fused(shape, colour, structure, texture=None, beta_s=0.6, beta_t=0.6):
            return _ORIG_FUSE(shape, colour, structure, texture, beta_s=bs, beta_t=bt)
        pv._fuse_recognition = _fused

    def _patched(fr, depth=None):
        fov, gz = holder.get("fov"), holder.get("gaze")
        if mode == "prod" or depth is None or fov is None:
            return _ORIG_SEGMENTS(fr, depth)
        if mode == "gate":
            from process.video import _depth_segments
            return _depth_segments(depth, min_frac=float(min_frac))
        masks = (_focal_segments(depth, fov, width) if "band" in mode
                 else _ORIG_SEGMENTS(fr, depth))
        return _by_gaze(masks, gz) if "gaze" in mode else masks

    pv._segment_objects = _patched
    triples = []
    try:
        for i in range(len(frames)):
            im = np.asarray(frames[i], dtype=float)
            d = nearness(depths[i])                  # канал субстрата, не метры капчура
            gx, gy, fov = _gaze(vs, im, d)
            holder["fov"], holder["gaze"] = fov, (gx, gy)
            v = rt.see_place(im).get("view")
            if v is None:
                continue
            objs = (rt.see_object(im, d) or {}).get("objects") or []
            if stats is not None:
                _collect(stats, d, fov, (gx, gy))
            if objs:
                triples.append((int(lap[i]), v, objs[0]["id"]))
    finally:
        pv._segment_objects = _ORIG_SEGMENTS
        pv._fuse_recognition = _ORIG_FUSE
    return triples


def _collect(stats, depth, fov, gaze):
    """A · что взяла объектная половина на этом кадре (продакшеновские маски)."""
    masks = _ORIG_SEGMENTS(None, depth)
    if not masks:
        stats["empty"] += 1
        return
    shape = masks[0].shape
    d = _fit(depth, shape)
    f = _fit(np.asarray(fov, dtype=float), shape) > 0.5
    gx, gy = gaze
    gy_i, gx_i = int(np.clip(gy * shape[0], 0, shape[0] - 1)), int(np.clip(gx * shape[1], 0, shape[1] - 1))
    top = masks[0]
    spread = _spread(d)
    inside = d[top]
    stats["n_masks"].append(len(masks))
    stats["area_top"].append(float(top.sum()) / top.size)
    stats["area_5"].append(float(np.clip(sum(m.sum() for m in masks[:5]), 0, top.size)) / top.size)
    # сколько ДАЛЬНОСТЕЙ слито внутри взятой маски — её собственный разброс против разброса сцены
    stats["spread_in"].append(
        float(np.median(np.abs(inside - np.median(inside))) * 1.4826) / spread if inside.size else 0.0)
    stats["hit_top"].append(bool(top[gy_i, gx_i]))
    stats["hit_any"].append(any(bool(m[gy_i, gx_i]) for m in masks[:5]))
    # дальность взгляда против дальности взятой маски — в разбросах сцены
    if f.any() and inside.size:
        stats["gaze_gap"].append(abs(float(np.median(d[f])) - float(np.median(inside))) / spread)
    # толщина фовеа — из чего полоса берёт ширину, если брать её без констант
    if f.any():
        di = d[f]
        stats["fov_mad"].append(float(np.median(np.abs(di - np.median(di))) * 1.4826) / spread)


def main():
    fp, dp, pp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dp, pp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    lap = np.load(pp)[:, 3].astype(int)
    n = int(os.environ.get("FOCAL_N", len(frames)))
    frames, depths, lap = frames[:n], depths[:n], lap[:n]
    print(f"{os.path.basename(DATA)} — {len(frames)} кадров, круги {sorted(set(lap.tolist()))}\n")

    stats = {k: [] for k in ("n_masks", "area_top", "area_5", "spread_in", "hit_top", "hit_any",
                             "gaze_gap", "fov_mad")}
    stats["empty"] = 0
    base = _run(frames, depths, lap, "prod", stats=stats)

    print("=== A · что берёт объектная половина (продакшен, медиана [квартили]) ===")
    print(f"   масок в кадре ............... {_q(stats['n_masks'])}   (пустых кадров {stats['empty']})")
    print(f"   доля кадра у взятой маски ... {_q(stats['area_top'])}")
    print(f"   доля кадра у взятых пяти .... {_q(stats['area_5'])}")
    print(f"   разброс глубины ВНУТРИ неё .. {_q(stats['spread_in'])} собственных разбросов сцены")
    print(f"   |взгляд − маска| по глубине . {_q(stats['gaze_gap'])} разброса")
    print(f"   толщина самой фовеа ......... {_q(stats['fov_mad'])} разброса")
    ht = float(np.mean(stats["hit_top"])) if stats["hit_top"] else 0.0
    ha = float(np.mean(stats["hit_any"])) if stats["hit_any"] else 0.0
    print(f"   ⊙ СТЫК: взгляд попадает во взятую маску {ht:.0%}, хоть в одну из пяти {ha:.0%}")

    print("\n=== B · тот же участок на другом круге → тот же самоучёный id ===")
    print("   ⊙ форма и цвет стоят в векторе ВСЕГДА — beta двигают только структуру и фактуру,")
    print("     поэтому ветки подписаны тем, что реально лежит в слиянии.")
    print(f"   {'что в слиянии':>30} {'предметов':>10} {'узнавание':>10} {'случайно':>12}")
    rows = []
    for label, mode, arg in (("продакшен: +структ.6 +факт.6", "prod", None),
                             ("маска по взгляду, без полосы", "gaze", None),
                             ("полоса = толщина фовеа", "band", None),
                             ("полоса ½ разброса сцены", "band", 0.5),
                             ("порог вещи 0.1% (гуще)", "gate", 0.001),
                             ("порог вещи 2% (реже)", "gate", 0.02),
                             ("форма+цвет+структ.6 (без факт.)", "facet", (0.6, 0.0)),
                             ("форма+цвет+факт.6 (без структ.)", "facet", (0.0, 0.6)),
                             ("форма+цвет+структура 1.0", "facet", (1.0, 0.0)),
                             ("форма+цвет+фактура 1.0", "facet", (0.0, 1.0))):
        tr = (base if mode == "prod" else
              _run(frames, depths, lap, mode, min_frac=arg) if mode == "gate" else
              _run(frames, depths, lap, mode, betas=arg) if mode == "facet" else
              _run(frames, depths, lap, mode, arg))
        if not tr:
            print(f"   {label:>28} {'—':>10} {'нет предметов':>10}")
            continue
        real, cnt = agreement(tr)
        nm, ns = _null(tr)
        ids = len({t[2] for t in tr})
        rows.append((label, ids, real, nm, ns, cnt))
        print(f"   {label:>30} {ids:>10} {real:>9.0%} {nm:>8.0%} ± {ns:.0%}  (n={cnt})")

    print("\n=== вердикт ===")
    rows = [r for r in rows if r[5] > 0]          # ветка без пар мест ничего не утверждает
    if not rows:
        print("  ⊘ ни одной пары «то же место на другом круге» — нужен заезд с ≥2 кругами")
        print("    (FOCAL_N обрезал прогон до одного круга?), либо орган не нашёл предметов вовсе")
        return 1
    # Судить по СЫРОМУ проценту нельзя: он растёт, когда орган сваливает всё в одну личность
    # (тогда и перемешивание угадывает). Несёт утверждение ЗАЗОР над своим же случаем.
    # ⚠ И зазора мало: ветка, которая ОТБРАСЫВАЕТ половину мест, отвечает на вопрос полегче
    # («порог 2%» дал +38% на n=46 против 90 и был объявлен рычагом — это отбор лёгких, не выигрыш).
    # Поэтому сравниваются только ветки сопоставимого ОХВАТА, а остальные печатаются отдельно.
    margin = lambda r: r[2] - r[3]
    prod = rows[0]
    fair = [r for r in rows[1:] if r[5] >= 0.8 * prod[5]]
    narrow = [r for r in rows[1:] if r[5] < 0.8 * prod[5]]
    best = max(fair, key=margin) if fair else None
    print(f"  продакшен: {prod[1]} предметов, {prod[2]:.0%} против {prod[3]:.0%}±{prod[4]:.0%} "
          f"→ {margin(prod):+.0%} ({margin(prod) / max(prod[4], 1e-9):.1f}σ)")
    for r in narrow:
        print(f"  ⊘ {r[0].strip()}: {margin(r):+.0%} — но охват n={r[5]} против {prod[5]}, "
              f"вопрос ЛЕГЧЕ, не сравнивается")
    if best is None:
        print("  ⊘ ни одна ветка не удержала охват — сравнивать не с чем")
        return 0
    print(f"  лучшая ветка ({best[0].strip()}): {best[1]} предметов, {best[2]:.0%} против "
          f"{best[3]:.0%}±{best[4]:.0%} → {margin(best):+.0%} ({margin(best) / max(best[4], 1e-9):.1f}σ)")
    worst = min(fair, key=margin)
    print(f"  худшая ветка  ({worst[0].strip()}): {margin(worst):+.0%} "
          f"({margin(worst) / max(worst[4], 1e-9):.1f}σ)")
    if margin(best) - margin(prod) < 2 * max(best[4], prod[4]):
        print("  ⊘ ни одна правка не выигрывает УБЕДИТЕЛЬНО — разница меньше двух собственных σ.")
        print("    Значит рычаг не здесь: ни дальность, ни размер вещи, ни акцент грани вычитанием")
        print("    (подробности и полный ⊗-список — в док-строке файла).")
    else:
        print("  ⊙ ветка выигрывает больше двух σ — читать её как настоящий рычаг, а не как шум.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
