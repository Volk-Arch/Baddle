"""object_chunk_probe — УЗНАЁТСЯ ЛИ ВЕЩЬ С ДРУГОГО РАКУРСА, И ЧТО ЭТОМУ МЕШАЕТ.

⭐ ВОПРОС. Прежний объектный этаж резал маски из карты дальности и отдавал ноль; он снесён 08-27, и
объектной личности у восприятия не стало. Замена названа так: **объект есть то, что не меняется,
когда меняюсь я**, то есть чанк над несколькими фиксациями. Проба спрашивает у этой рамки ровно
то, чем она живёт: предъявили вещь тремя ракурсами → предъявили ЧЕТВЁРТЫМ → чья это вещь?

⚠⚠ МИР ПРЕДЪЯВЛЯЕТСЯ ТАК, КАК ОН СЕБЯ ПРЕДЪЯВЛЯЕТ. Вещь занимает **4…12° поля** (36…109 px на
источнике 1024@90°), а не весь кадр, и лежит на своей фактуре: пустое поле дало бы саккадному полю
единственный максимум и превратило бы скан в один и тот же взгляд.

⭐⭐⭐⭐⭐ ЧТО ЭТА ПРОБА НАШЛА (08-27 вечер) — ЛОГ-ПОЛЯРНЫЙ КОД ИНВАРИАНТЕН К МАСШТАБУ И НЕ
ИНВАРИАНТЕН К ТОМУ, КУДА СЕЛ ГЛАЗ. Взгляд точно на вещь даёт **100%** на НОВОМ ракурсе; промах в
десять пикселей (1.1°) роняет до 20-40%; посадка саккадного поля — 20% при случайных 10%.
Это не дефект признака, а геометрия: лог-полярность снимает МАСШТАБ и ПОВОРОТ вокруг точки
фиксации, а перенос самой точки перекладывает узор на другие клетки по построению.
⇒ **② упирается не в чанкование, а в ПОСАДКУ ВЗГЛЯДА.** Пока у саккады нет воспроизводимой точки
посадки на вещи, вид при фиксации не повторяется, и чанковать нечего.
⊗ И суперпозиция фиксаций этого не спасает: чанк как композит различает свои вещи от чужих с AUC
**0.5248** — монеткой. Это ровно граница честности дома: интерференция даёт БИССЕКТРИСУ, а не сумму.

⭐⭐⭐⭐⭐ И ВОТ ЧТО НАШЛОСЬ 08-30, КОГДА У СКАНА СПРОСИЛИ ЕГО СОБСТВЕННЫЕ АКТЫ: **ПОСАДКА ЕСТЬ, И
ОНА ВОСПРОИЗВОДИМА — ПРОСТО ОНА НЕ В ТОЙ ФИКСАЦИИ, КОТОРУЮ ЧИТАЕТ ТРАКТ.**

    поза 0   вещь в (281, 202)      фиксации: 512,288 → 300,208 → 280,186 → 274,213 → …
    поза 3   вещь в (742, 187)      фиксации: 512,288 → 711,182 → 727,206 → 760,206 → …

Нулевая фиксация стои́т в ЦЕНТРЕ КАДРА у всех вещей и всех поз — это УНАСЛЕДОВАННЫЙ взгляд, глаз
смотрит оттуда, где стоял, и НИКАКОГО ВЫБОРА в ней нет. Первая ВЫБРАННАЯ садится на вещь и
одинакова для всех вещей одной позы (ландшафт находит вещь РАНЬШЕ личности — он и не про личность).
⇒ **ярлык, который тракт грунтует нулевой фиксацией, грунтуется взглядом в никуда** — и её чтение
здесь честно выходит на уровень случайного (13% при 10%). Отсчёт ВЕЩИ начинается с первой
выбранной, и `adapters/bound_thing` получает акты уже относительными: отсчёт принадлежит ОСМОТРУ,
потому что «первая фиксация на вещи» есть свойство ВСТРЕЧИ, а не памяти.

⭐ ЧЕТВЁРТОЕ ЧТЕНИЕ — ПРИВЯЗКА (ⓓ), И ОНО ПРЕДРЕГИСТРИРОВАНО. Гипотеза: вещь, собранная привязкой
вида к акту (`bind`, сумма ПАР обратима) и узнаваемая ПОДТВЕРЖДЁННЫМ ОЖИДАНИЕМ (`match`), бьёт
голосование по фиксациям врозь (ⓒ) — то есть примитив несёт своё, а не повторяет k-NN.
⚠ ОГРАНИЧЕНИЕ НАЗВАНО ДО ПРОГОНА: акт живёт в РАДИАНАХ, а стимул меняет угловой размер вещи вчетверо
(4…12°). `env` у ⓒ к масштабу инвариантна ПО ГЕОМЕТРИИ, привязка — нет. Значит если ⓓ проиграет,
первый подозреваемый — МАСШТАБ АКТА, а не привязка, и это надо проверять, а не заключать.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_chunk_probe.py
        OCP_SEEDS=8 — довести сравнение до мощности
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.bound_thing import Thing                                   # noqa: E402
from adapters.eye import default_eye                                     # noqa: E402
from core.belief_core import BeliefCore                                  # noqa: E402
from core.vision_concepts import VisionConcepts                          # noqa: E402
from process.saccade import saccade                                      # noqa: E402

W, H, FOV = 1024, 576, 90.0
FOCAL = (W * 0.5) / np.tan(np.radians(FOV) * 0.5)
THINGS = "АБВГДЕЖЗИК"
FONT = "C:/Windows/Fonts/arial.ttf"
POSES = [(4.0, -0.45, -0.30), (8.0, 0.35, 0.25), (12.0, -0.20, 0.40), (6.0, 0.45, -0.35)]


def _nop(*_x):
    """Скан здесь не узнаёт — он только ходит: личность спрашивают ниже, и разными способами."""
    return None, 0.0, None


def scene(ch: str, deg: float, cx: float, cy: float, seed: int) -> np.ndarray:
    """Кадр: вещь углового размера `deg` в точке (cx, cy) долей полукадра, на своей фактуре."""
    rng = np.random.default_rng(seed)
    img = Image.fromarray((rng.random((H, W)) * 40.0 + 100.0).astype(np.uint8), "L")
    f = ImageFont.truetype(FONT, int(round(FOCAL * np.tan(np.radians(deg)))))
    ImageDraw.Draw(img).text((W * 0.5 + cx * W * 0.5, H * 0.5 + cy * H * 0.5), ch,
                             fill=20, font=f, anchor="mm")
    return np.repeat(np.asarray(img, dtype=np.uint8)[:, :, None], 3, axis=2)


def run(n_fix: int = 6, seed: int = 0) -> dict:
    """Учим вещь ТРЕМЯ ракурсами, спрашиваем ЧЕТВЁРТЫМ. Глаз ходит по кадру САМ (`saccade`), взгляд
    ниоткуда не подсказан — ни в обучении, ни в вопросе."""
    eye = default_eye()
    bc = BeliefCore()
    frames = {(ch, p): scene(ch, *POSES[p], seed=seed * 17 + 7 * p + (1000 if p == 3 else 0))
              for ch in THINGS for p in range(4)}

    def examine(a):
        """ОСМОТР ВЕЩИ. Акты берутся У САМОГО СКАНА (`fix["act"]`, радианы), а не пере-выводятся из
        округлённых пикселей; кадр раскладывается ОДИН раз, и взгляды по нему ходят даром.
        Отдаёт акты абсолютные (для взгляда) и ОТНОСИТЕЛЬНЫЕ — от первой ВЫБРАННОЙ фиксации."""
        arr = np.asarray(a)
        fr = eye.frames(arr)
        acts = [tuple(f["act"]) for f in saccade(arr, _nop, n_fixations=n_fix, frames_obj=fr)]
        o = acts[1] if len(acts) > 1 else acts[0]
        rel = [(g[0] - o[0], g[1] - o[1]) for g in acts]
        return acts, rel, [eye.look(fr, gaze=g) for g in acts]

    def code(s) -> np.ndarray:
        e = np.asarray(s.env, dtype=float)
        return e / (np.linalg.norm(e) + 1e-9)

    train, things, views_of = {}, {ch: Thing(eye) for ch in THINGS}, {}
    for ch in THINGS:
        for p in range(3):
            _abs, rel, views = examine(frames[(ch, p)])
            views_of[(ch, p)] = views
            for j, (g, s) in enumerate(zip(rel, views)):
                train[(ch, p, j)] = code(s)
                things[ch].see(np.asarray(s.z), g)
    # ⊙ ВЕЩЬ ЕСТЬ ТО, ЧТО ТОРЧИТ: остаток против собственной погоды, В ЕДИНИЦАХ ПРИЗНАКА, до
    # проекции. Мерено: зазор своё−чужое +0.084 сырым видом против +0.635 остатком.
    wx = np.stack(list(train.values())).mean(0)
    apart = [(ch, bc._project(v - wx)) for (ch, _p, _j), v in train.items()]
    # ⓑ ⚠⚠ ЗДЕСЬ СУДЬЯ СТРОИЛ СВОЮ КОПИЮ ОРГАНА — смешивал виды сам и сам же их сравнивал, то есть
    #   мерил МОЁ ПРЕДСТАВЛЕНИЕ о том, как хранит тракт. Спрашиваем сам орган: учим его теми же
    #   осмотрами и его же и спрашиваем, ровно как это делает `feed_visual_field`.
    vc = VisionConcepts(n_units=256, seed=11)
    for ch in THINGS:
        for p in range(3):
            for s_ in views_of[(ch, p)]:
                vc.learn(code(s_), ch)

    def nearest(lib, q):
        return max(lib, key=lambda t: float(np.cos(q - t[1]).mean()))[0]

    # ⓔ ОКНО ФИКСАЦИЙ — ТОТ ЖЕ МЕХАНИЗМ, ЧТО РОЖДАЕТ МЕСТО, РУНГОМ НИЖЕ. Место складывается из
    #   видов сцены на КАДР; вещь — из видов при ФИКСАЦИИ. Ничего не строится: `accrete_window`
    #   держит резонирующее и осыпает остальное, `_chunk_aged` сжимает пережившее распад ВМЕСТЕ в
    #   ОДИН чанк, и теста на членство там нет по устройству. `fray` берётся ТЕМ ЖЕ, чем у места, —
    #   собственной скоростью изменения вида против её же разброса. Ни дальности, ни вергенции.
    win = BeliefCore(n_units=256, seed=42)
    owner: dict = {}                       # чанк → чья это вещь (по членам окна)

    def look_window(bc, ch, p, views, fold=True):
        """Осмотр целиком: виды входят по одному, в конце осмотр СВОРАЧИВАЕТСЯ — и то, что
        пережило распад вместе, становится чанком."""
        prev, changes = None, []
        for j, s in enumerate(views):
            f = code(s)
            d = 0.0 if prev is None else 1.0 - float(prev @ f)
            prev = f
            fray = 1.0
            if len(changes) >= 3:
                m, sd = float(np.mean(changes)), float(np.std(changes)) or 1e-9
                fray = 1.0 + max(0.0, (d - m) / sd)
            changes.append(d)
            bc.accrete_window([(f"{ch}#{p}#{j}", bc._project(f))], fray=fray,
                              capacity=5, chunk_min=3)
        if fold:                            # осмотр кончился — свернуть его целиком
            bc.accrete_window([], fray=1.0, capacity=0, chunk_min=3)

    for ch in THINGS:
        for p in range(3):
            before = set(win._durable_chunks)
            look_window(win, ch, p, [v for v in views_of[(ch, p)]])
            for k in win._durable_chunks:
                if k not in before:
                    owner[k] = ch

    hit_vote = hit_one = hit_blend = hit_bind = hit_win = fired = 0
    for ch in THINGS:
        _abs, rel, views = examine(frames[(ch, 3)])
        qs = [bc._project(code(s) - wx) for s in views]
        v = [nearest(apart, q) for q in qs]
        hit_vote += int(max(set(v), key=v.count) == ch)
        hit_one += int(v[0] == ch)
        _got = [g for g in (vc.recognize(code(s_))[0] for s_ in views) if g]
        hit_blend += int(bool(_got) and max(set(_got), key=_got.count) == ch)
        # ⓓ ПРИВЯЗКА: вещь узнаётся ПОДТВЕРЖДЁННЫМ ОЖИДАНИЕМ — что память обещает увидеть при
        #   ЭТОМ акте против того, что глаз видит сейчас. Не похожесть кода, а сбывшееся обещание.
        zs = [np.asarray(s.z) for s in views]
        sc = [sum(things[c].match(z, g) for z, g in zip(zs, rel)) for c in THINGS]
        hit_bind += int(THINGS[int(np.argmax(sc))] == ch)
        # ⓔ «ЭТА ЖЕ ВЕЩЬ?» ЧИТАЕТСЯ ТАК ЖЕ, КАК «Я ЗДЕСЬ УЖЕ БЫЛ»: осмотр складывается в то же
        #   поле, и вещью назовётся тот чанк, который УГЛУБИЛСЯ. Не argmax по складу — запись
        #   уже случившегося оседания.
        w0 = {k: v[1] for k, v in win._durable_chunks.items()}
        look_window(win, "?", 3, views)
        deep = [k for k, v in win._durable_chunks.items()
                if k in w0 and v[1] > w0[k] + 1e-9 and k in owner]
        fired += int(bool(deep))
        hit_win += int(bool(deep) and owner[max(deep, key=lambda k: win._durable_chunks[k][1]
                                                - w0[k])] == ch)
    # ⓕ ЖИВОЙ ПУТЬ ЦЕЛИКОМ — `feed_visual_field`, тот самый вход, которым смотрит субстрат.
    #   Прочие чтения зовут орган напрямую; этот проходит скан, фовеацию, узнавание и запись так,
    #   как они идут в проде. Он и есть гейт того, что ЯРЛЫК ГРУНТУЕТ ВЫБРАННЫЕ фиксации: до
    #   08-30 учил только нулевой взгляд — унаследованный, ни на что не смотрящий.
    hit_live = 0
    try:
        from api.runtime import Runtime
        rt = Runtime()
        for ch in THINGS:
            for p in range(3):
                rt.feed_visual_field(np.asarray(frames[(ch, p)]), label=ch, n_fixations=n_fix)
        for ch in THINGS:
            res = rt.feed_visual_field(np.asarray(frames[(ch, 3)]), n_fixations=n_fix)
            got = [c for c in (res.get("scene") or []) if c]
            hit_live += int(bool(got) and max(set(got), key=got.count) == ch)
    except Exception as e:
        print("  [живой путь пропущен] %s: %s" % (type(e).__name__, str(e)[:70]))
        hit_live = -1
    n = len(THINGS)
    return {"ОДНА фиксация — ярлык грунтует ЕЁ (взгляд унаследован)": hit_one / n,
            "⭐ ЖИВОЙ ПУТЬ `feed_visual_field` — учим ярлыком, спрашиваем сканом":
                (hit_live / n) if hit_live >= 0 else float("nan"),
            "ЖИВОЙ УЗНАВАТЕЛЬ `vision_concepts`, голос скана": hit_blend / n,
            "ГОЛОСОВАНИЕ по фиксациям скана, виды ВРОЗЬ": hit_vote / n,
            "ПРИВЯЗКА видов к актам скана (`bound_thing`)": hit_bind / n,
            "ОКНО ФИКСАЦИЙ — чанк, который углубился": hit_win / n,
            "   …из них: доля вопросов, где вообще что-то углубилось": fired / n,
            "соперник: случайный": 1.0 / n}


def main():
    # ⚠⚠ МОЩНОСТЬ ГЕЙТА ОБЪЯВЛЕНА, ПОТОМУ ЧТО ОНА ЖЕ И БЫЛА ЛОВУШКОЙ (08-28). На трёх сидах разброс
    # выходит ±5…9 п.п. — того же порядка, что различия, по которым я весь день расставлял причины
    # (20 · 23 · 33 · 40 · 47 · 50). Различить 87 от 33 три сида могут, 20 от 33 — нет. Число сидов
    # задаётся снаружи (`OCP_SEEDS`), чтобы сравнение можно было ДОВЕСТИ до мощности, а не читать
    # мнение как замер.
    n_seeds = int(os.environ.get("OCP_SEEDS", "3"))
    rs = [run(seed=k) for k in range(n_seeds)]
    print("=" * 82)
    print(f"ВЕЩЬ С ДРУГОГО РАКУРСА — глаз ходит САМ, взгляд ниоткуда не подсказан "
          f"({n_seeds} сид{'а' if 2 <= n_seeds <= 4 else 'ов'}, {len(THINGS)} вещей)")
    for k in rs[0]:
        v = [r[k] for r in rs]
        se = float(np.std(v)) / max(1.0, np.sqrt(len(v)))       # ошибка СРЕДНЕГО, а не разброс
        print(f"  {k:<52}{np.mean(v):6.0%} ±{np.std(v):.0%}  (ср.ош. ±{se:.1%})")
    own = float(np.mean([r["ГОЛОСОВАНИЕ по фиксациям скана, виды ВРОЗЬ"] for r in rs]))
    bnd = float(np.mean([r["ПРИВЯЗКА видов к актам скана (`bound_thing`)"] for r in rs]))
    rnd = float(np.mean([r["соперник: случайный"] for r in rs]))
    # ⊙ СРАВНЕНИЕ ПАРНОЕ: обе величины сняты на ОДНОМ скане одного сида, значит спрашивать надо
    #   разность по сидам, а не два разброса порознь.
    d = np.array([r["ПРИВЯЗКА видов к актам скана (`bound_thing`)"]
                  - r["ГОЛОСОВАНИЕ по фиксациям скана, виды ВРОЗЬ"] for r in rs], dtype=float)
    sed = float(np.std(d)) / max(1.0, np.sqrt(len(d)))
    print("-" * 82)
    print(f"ПАРНО, привязка − голосование: {d.mean():+.1%} ±{sed:.1%}   "
          f"хуже НИ НА ОДНОМ сиде: {'ДА' if np.all(d >= 0) else '⊗ НЕТ'}")
    print("ВЕРДИКТ:", f"PASS — {own:.0%} против случайных {rnd:.0%}: посадка НЕ НУЖНА, вещь есть "
          f"то, за что голосует скан" if own > 2.0 * rnd else f"FAIL — {own:.0%} против {rnd:.0%}")
    print("  ПРИВЯЗКА:", f"НЕСЁТ СВОЁ — {bnd:.0%} против {own:.0%} у голосования"
          if d.mean() > 2.0 * sed else
          f"⊗ своего не несёт — {bnd:.0%} против {own:.0%}, разность в пределах ошибки")
    print("=" * 82)


if __name__ == "__main__":
    main()
