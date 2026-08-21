"""object_vitals — БЫСТРЫЙ ГЕЙТ ВСЕГО ОБЪЕКТНОГО ЭТАЖА, один прогон, одна печать.

⊙ Зачем ещё одна проба, когда есть `object_persistence` и `facet_resolution`. Затем, что вопрос
«стало лучше или хуже» требует ОБОИХ, а они гоняются порознь по 1441 и 500 кадров и отвечают минуты.
Судить правку двумя медленными прогонами — значит судить её редко. Здесь всё, что нужно решению,
снимается ЗА ОДИН проход по короткому куску: сегментация, удержание и различимость адреса плюс
синтетическая способность структуры. Это НЕ замена тем двум — их полные числа остаются приговором;
это то, чем правку смотрят, пока её делают.

⚠⚠ ЧЕРЕЗ ПРОДАКШЕН И ТОЛЬКО. Кадры идут в `feed_visual_field` (он ВЕДЁТ фовею; прямой `see_object`
глаз не двигает, а порог обнаружения локален ко взгляду), адрес читается у продакшена
(`_object_addr`), а не пересчитывается здесь. Проба, воспроизводящая тракт вместо вызова, слепа к
правкам в нём по построению — этим уже был испорчен один гейт (см. `facet_resolution_probe`).

⚠ «ТА ЖЕ ВЕЩЬ» ОПРЕДЕЛЯЕТСЯ НЕ ЛИЧНОСТЬЮ СУБСТРАТА — это был бы круг, личность и назначается
адресом. Берётся НЕПРЕРЫВНОСТЬ ПОЛОЖЕНИЯ (ближайшая по позиции маска следующего кадра), а «разные» —
маски, разнесённые по записи, то есть почти наверняка другая вещь. Та же посылка, что у
`facet_resolution_probe`.

## ЧТО ЧИТАТЬ (пары обязательны — поодиночке каждая геймится)

  ① СЕГМЕНТАЦИЯ  — масок на кадр ⊕ доля кадров БЕЗ единой маски. Меньше масок при РОСТЕ пустых
                   кадров = вещи потеряны; меньше масок при ПАДЕНИИ пустых = перестали дробить.
  ② УДЕРЖАНИЕ    — доля предметов, доживших до следующего кадра (пулом по событиям, не медианой
                   долей: у долей при 1-3 предметах решётка).
  ③ РАЗЛИЧИМОСТЬ — адрес той же вещи против чужой. ⚠ Читать ВМЕСТЕ с ②: рост удержания при падении
                   различимости — это слипание, а не непрерывность.
  ④ СПОСОБНОСТЬ  — зеркало и порядок частей (синтетика, `structure_capability_probe` дословно).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_vitals_probe.py
     OV_N=…  кадров (умолчание 200) · RT_SET=… запись
⚠ Глубина здесь ВСЕГДА даровая (у записи нет второго глаза): выводы — про МИР, а не про глаз.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

import process.video as _pv  # noqa: E402
from api.runtime import Runtime  # noqa: E402
from utils.recording import open_set  # noqa: E402

N = int(os.environ.get("OV_N", 90))          # ⊙ 30 ТОЛСТЫХ тиков — столько же предметов,
#                                              что прежние 200 лёгких, и секунды вместо минут
FAR = 60          # кадров врозь = почти наверняка другая вещь


def _cos(a, b):
    return float(a @ b / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


def main() -> int:
    rec = open_set(n=N)
    if rec is None:
        print(f"  [SKIP] нужна запись с глубиной (RT_SET={os.environ.get('RT_SET', 'carla_drive_route')})")
        return 1
    n = min(N, rec.n)
    rt = Runtime(auto_load=False)

    # ⊗⊗⊗⊗ ШПИОН ЗА `_segment_objects` СНЯТ ВМЕСТЕ СО ВТОРЫМ ПУТЁМ. 08-16 все три входа в зрение
    # сведены к одному: углы объявляет `retina_angles`, данные кладутся на них, очертания растит
    # СЦЕНА — и прямого вызова сегментации в тракте больше нет ни на одном входе.
    # ⚠ Считается то, что вход ВОЗВРАЩАЕТ, а не подменённая функция: подмена мерила бы путь,
    # которого не существует, и печатала бы честные нули про несуществующее.
    seg_n: list = []
    unlooked: list = []
    gaze_tr: list = []                       # V12: куда смотрел глаз на каждом толстом тике
    recs: list = []            # (кадр, cx, cy, адрес)
    confs: list = []           # уверенность граней — форма · цвет · структура · фактура
    prev: set = set()
    surv = tot = 0
    collide = n_seen = 0
    born_edge = born_reborn = born_n = 0
    died_gone = died_renamed = 0
    held_sz: list = []
    prev_pos: dict = {}
    life: dict = {}          # id → [кадр рожд., кадр посл., близость рожд., близость посл.]
    empty = 0
    try:
        for i in range(n):
            # ⭐ ПАРА ГЛАЗ, ЕСЛИ ЗАПИСЬ ЕЁ НЕСЁТ — выбор делает `feed_kwargs`, а не эта строка.
            # ⊗ Прежде здесь стояла даровая безусловно, и орган судился вдвое успешнее, чем есть
            # (уверенность 0.983 против 0.757). Гейт — `gift_depth_probe`.
            _fk = {k: v for k, v in rec.feed_kwargs(i).items() if k != "gift_depth"}
            # ⭐⭐⭐⭐ ЕЗДОВОЙ ТИК, А НЕ ВХОД МИМО НЕГО (A′#9, 08-19). Проба кормила
            # `feed_visual_field` напрямую — а на этом пути СЦЕНА НЕ СТРОИТСЯ, значит нет ни поля,
            # ни величин, которые на него переехали (фактура 08-18, цвет 08-19). Адрес судился в
            # мире, которого в проде нет. Мерено ручкой `BADDLE_CHROMA_FIELD`: числа с полем и без
            # СОВПАЛИ ДО ЦИФРЫ (0.560 · 0.045 · 25 личностей) — то есть поле сюда не доходило вовсе,
            # и это тот же класс, что «зелёный гейт над неисполняющимся участком».
            # ⊙ Теперь путь ровно продакшенный: толстый тик строит сцену, поле и предметы, а проба
            # ЧИТАЕТ то, что этаж предъявил (`_object_last_seen`), не подменяя ни шага.
            # ⊙ РИТМ ПРОДА: толстый тик каждый третий, тонкие между ними. Это и дешевле втрое, и
            # честнее — предметы в проде пересобираются именно на толстых, а между ними СЦЕНА
            # ПРОДОЛЖАЕТСЯ (`carry`), и судить надо ровно это.
            _thick = (i % 3 == 0)
            rt.feed_video_frame(rec.frame(i),
                                frame_right=(_fk.get("frame_right") if _thick else None),
                                depth_law=_fk.get("law"), skip_recall=True, dt=0.06,
                                thin=not _thick)
            if not _thick:
                continue
            seen = list(getattr(rt, "_object_last_seen", []) or [])
            # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО `_r0.get("n_objects", 0)`, А ТАКОГО КЛЮЧА `feed_visual_field` НЕ
            # ВОЗВРАЩАЕТ ВОВСЕ — он отдаёт `scene · n_fixations · spatial · objects · place ·
            # fixations`. Умолчание превращало это в ЧЕСТНЫЙ НОЛЬ, и заголовок пробы печатал
            # «масок на кадр: медиана 0 · максимум 0» рядом со строкой «кадров без предмета: 0%» —
            # два взаимоисключающих утверждения подряд, и ни одно не выглядело поломкой.
            # ⊙ Это тот самый класс, что дом ставит ВЫШЕ проглоченного исключения: `get` с
            # умолчанием не молчит, он ВОЗВРАЩАЕТ ЧИСЛО, и слепнут все, кто его читает.
            # ⇒ считается то, что этаж реально предъявил на кадре, — та же величина, из которой
            # ниже берётся доля пустых кадров, поэтому пара наконец согласована.
            seg_n.append(len(seen))
            # ⊙ СКОЛЬКО ВЕЩЕЙ ГЛАЗ НЕ ПОСМОТРЕЛ — открытая половина V8 (08-21): подпись копится
            #   ПРОВЕДЕНИЕМ ВЗГЛЯДА, значит «посещает ли взгляд вещи» есть вопрос К ЭТОМУ судье.
            #   Величина публиковалась и не читалась НИКЕМ (гейт `wiring`, мёртвая публикация).
            unlooked.append(int(getattr(rt, "_object_unlooked", 0) or 0))
            _vs = getattr(rt, "_video_stream", None)
            _gz = getattr(_vs, "_gaze", None)
            if _gz is not None:
                gaze_tr.append((float(_gz[0]), float(_gz[1])))
            held = {s["id"] for s in seen}
            if not seen:
                empty += 1
            # ⚠⚠ ДВЕ МАСКИ ОДНОГО КАДРА С ОДНИМ id — ВЕЛИЧИНА ДВУСМЫСЛЕННАЯ, и печатается
            # именно так. Это либо «слили разные вещи» (дефект), либо «узнали ФРАГМЕНТЫ одной»
            # (верно). Мерено 08-02: запрет таких совпадений убирает их начисто и при этом РОНЯЕТ
            # удержание 0.533 → 0.433 и различимость 0.817 → 0.797 ⇒ здесь они в основном законны.
            # Читать как СИГНАЛ ТРЕВОГИ при резком росте, а не как дефект сам по себе.
            if len(held) < len(seen):
                collide += len(seen) - len(held)
            n_seen += len(seen)
            surv += len(prev & held)
            tot += len(prev)
            # ⚠⚠ ПОЧЕМУ ПРЕДМЕТ «НЕ ДОЖИЛ» — ДВА СОВСЕМ РАЗНЫХ СОБЫТИЯ ПОД ОДНИМ ЧИСЛОМ.
            # · МАСКИ ТАМ БОЛЬШЕ НЕТ — сегментатор её не нашёл, или взгляд ушёл: это про
            #   обнаружение и про подвижность глаза, а не про узнавание;
            # · МАСКА ЕСТЬ, НО ПОД ДРУГИМ ИМЕНЕМ — вот это и есть провал узнавания.
            # Между соседними кадрами (0.06 с) вещь физически не исчезает, поэтому доля первого рода
            # и объясняет, почему «дожило» далеко от единицы.
            _pn = getattr(rt, "_object_pos", None) or {}
            for k, q in prev_pos.items():
                if k in held:
                    continue
                qx, qy = float(q["cx"]), float(q["cy"])
                near_now = min((abs(qx - float(_pn[j]["cx"])) + abs(qy - float(_pn[j]["cy"])))
                               for j in held if j in _pn) if any(j in _pn for j in held) else 9.0
                if near_now < 0.12:
                    died_renamed += 1
                else:
                    died_gone += 1
            held_sz.append(len(held))
            prev = held
            # ⊘ РОЖДЕНИЕ ЧЕСТНОЕ ИЛИ ПЕРЕ-РОЖДЕНИЕ. Новая личность на КРАЮ кадра — вещь вошла в
            # поле зрения. Новая личность ТАМ ЖЕ, где кадр назад исчезла другая, — вещь потеряли и
            # завели заново, и это дефект. Без этого различения «рождений стало больше/меньше» не
            # значит ни «хуже», ни «лучше».
            # ⊘⊘ ЖИЗНЬ ПРЕДМЕТА ОТ РОЖДЕНИЯ ДО СМЕРТИ (мысленный эксперимент Игоря 08-03): при
            # движении вперёд вещь обязана РОЖДАТЬСЯ на дальней границе зрения, УДЕРЖИВАТЬСЯ по мере
            # приближения и пропадать, уходя назад. Если рождения размазаны по всем дальностям —
            # предметы плодятся, а не удерживаются, и процесс не непрерывен.
            # ⊙ Дальность берётся ВЕРТИКАЛЬЮ (`cy`): при движении вперёд по плоскости пола далёкое
            # сидит у горизонта (малое cy), близкое — внизу кадра. Продакшен близость наружу не
            # публикует, а заводить её ради пробы значило бы менять тракт под измерение.
            _nn = {k: float(v["cy"]) for k, v in (getattr(rt, "_object_pos", None) or {}).items()}
            for s0 in seen:
                _k, _n = s0["id"], _nn.get(s0["id"])
                if _k not in life:
                    life[_k] = [i, i, _n, _n]
                else:
                    life[_k][1] = i
                    life[_k][3] = _n
            _pos_now = getattr(rt, "_object_pos", None) or {}
            _gone = {k: v for k, v in prev_pos.items() if k not in held}
            for s0 in seen:
                if s0.get("known"):
                    continue
                pnew = _pos_now.get(s0["id"])
                if pnew is None:
                    continue
                born_n += 1
                cx, cy = float(pnew["cx"]), float(pnew["cy"])
                near = min((abs(cx - float(q["cx"])) + abs(cy - float(q["cy"])))
                           for q in _gone.values()) if _gone else 9.0
                if near < 0.12:
                    born_reborn += 1
                elif min(cx, 1.0 - cx, cy, 1.0 - cy) < 0.15:
                    born_edge += 1
            prev_pos = {k: dict(v) for k, v in _pos_now.items() if k in held}
            addrs = getattr(rt, "_object_addr", None) or {}
            pos = getattr(rt, "_object_pos", None) or {}
            fcs = getattr(rt, "_object_facet_conf", None) or {}
            for s in seen:
                a, p = addrs.get(s["id"]), pos.get(s["id"])
                if a is not None and p is not None:
                    _mv = (getattr(rt, "_object_moving", None) or {}).get(s["id"])
                    recs.append((i, float(p["cx"]), float(p["cy"]), np.asarray(a, dtype=float),
                                 float(_mv) if _mv is not None else None))
                fc = fcs.get(s["id"])
                if fc is not None:
                    confs.append(fc)
    finally:
        pass

    same, diff = [], []
    by_frame: dict = {}
    for r in recs:
        by_frame.setdefault(r[0], []).append(r)
    for i, rs in by_frame.items():
        for r in rs:                                    # ТА ЖЕ — ближайшая по положению в СЛЕДУЮЩЕМ
            nxt = by_frame.get(i + 1) or []
            if nxt:
                q = min(nxt, key=lambda t: (t[1] - r[1]) ** 2 + (t[2] - r[2]) ** 2)
                if (q[1] - r[1]) ** 2 + (q[2] - r[2]) ** 2 < 0.04 and q[3].shape == r[3].shape:
                    same.append(_cos(r[3], q[3]))
            far = by_frame.get(i + FAR) or []           # РАЗНЫЕ — разнесённые по записи
            for q in far:
                if q[3].shape == r[3].shape:
                    diff.append(_cos(r[3], q[3]))

    sm = np.asarray(seg_n, dtype=float)
    print()
    # ⊗⊗ `DEPTH_OP` ЗДЕСЬ ОБЪЯВЛЯЛСЯ И НЕ ИСПОЛНЯЛСЯ: докстринг обещал `block|organ`, шапка печатала
    # то, что дали в среде, а глубина ВСЕГДА бралась даровая из записи. То есть с `DEPTH_OP=organ`
    # проба напечатала бы «глубина organ», судя даровую — ярлык, который ЛЖЁТ, хуже отсутствующего.
    # ⊙ Реализовать нельзя и по данным: у `carla_drive_route` нет `frames_right.npy`, а без второго
    # глаза зарабатывать нечем. ⇒ ручка снята, а единица названа честно и безусловно.
    print(f"запись {os.environ.get('RT_SET', 'carla_drive_route')} · кадров {n} · "
          f"глубина {'ЗАРАБОТАННАЯ парой' if rec.has_right else 'ДАРОВАЯ (эталон МИРА, не восприятие)'}")
    print()
    print("① СЕГМЕНТАЦИЯ")
    print(f"   масок на кадр: медиана {np.median(sm):.0f} · квартили "
          f"{np.percentile(sm,25):.0f}/{np.percentile(sm,75):.0f} · максимум {sm.max():.0f}")
    print(f"   кадров без единого ПРЕДМЕТА: {empty} ({empty/max(n,1):.0%})")
    if gaze_tr:
        # ⊙ V12: ЗАВЕРШАЕТ ЛИ ОБХОД тот механизм, что уже стои́т. Держащий устаёт и уступает
        #   (`saccade.hold_gaze`), но успевает ли вещь дождаться очереди, прежде чем уйдёт из поля.
        _d = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
              for a, b in zip(gaze_tr[1:], gaze_tr[:-1])]
        _jump = [x > 0.05 for x in _d]
        _runs, _cur = [], 0
        for j in _jump:
            if j:
                _runs.append(_cur + 1); _cur = 0
            else:
                _cur += 1
        _runs.append(_cur + 1)
        print(f"   ВЗГЛЯД: саккад {sum(_jump)} за {len(gaze_tr)} тиков · держится подряд медиана "
              f"{int(np.median(_runs))} тиков · размах хода {np.percentile(_d, 90):.3f} доли кадра")
    if unlooked:
        print(f"   вещей, которых глаз НЕ ПОСМОТРЕЛ: медиана {int(np.median(unlooked))} · "
              f"максимум {max(unlooked)}   ⊙ открытая половина V8")
    print()
    print("② УДЕРЖАНИЕ")
    print(f"   ⚠ ДВЕ МАСКИ С ОДНИМ id (двусмысленно: слипание ИЛИ фрагменты) — {collide} из {n_seen} "
          f"предъявлений ({collide/max(n_seen,1):.1%})")
    print(f"   дожило до следующего кадра: {surv}/{tot} = {surv/max(tot,1):.3f}")
    print()
    _dd = died_gone + died_renamed
    if _dd:
        print(f"   из НЕ доживших {_dd}: маски там БОЛЬШЕ НЕТ {died_gone} ({died_gone/_dd:.0%}) · "
              f"маска ЕСТЬ, имя другое {died_renamed} ({died_renamed/_dd:.0%})")
    if died_renamed:
        print("   ⊗ причина переименования — НЕ отбор кандидатов: октавный гейт зажимали целиком,")
        print("     числа не сдвинулись ни на единицу (за ним стоит `keys or list(protos)`).")
    if held_sz:
        print(f"   предметов В КАДРЕ одновременно: медиана {int(np.median(held_sz))} · "
              f"макс {int(max(held_sz))}")
    _lv = [(v[1] - v[0] + 1, v[2], v[3]) for v in life.values()]
    if _lv:
        _dur = sorted(x[0] for x in _lv)
        _b = [x[1] for x in _lv if x[1] is not None]
        _e = [x[2] for x in _lv if x[2] is not None]
        print(f"   ЖИЗНЬ личности, кадров: медиана {_dur[len(_dur)//2]} · "
              f"90-й {_dur[int(0.9*len(_dur))]} · макс {_dur[-1]} · всего личностей {len(_lv)}")
        if _b and _e:
            print(f"   ВЫСОТА в кадре (0 верх, 1 низ): при РОЖДЕНИИ медиана {np.median(_b):.2f} · "
                  f"при последнем виде {np.median(_e):.2f}")
            print(f"   ⇒ {'ПРИБЛИЖАЮТСЯ — рождаются выше, уходят ниже' if np.median(_e) > np.median(_b) + 0.02 else '⚠ НЕ приближаются: рождение и смерть на одной высоте'}")
    if born_n:
        print(f"   рождений {born_n}: НА КРАЮ (честный вход) {born_edge} · "
              f"ТАМ, ГДЕ ИСЧЕЗЛА ДРУГАЯ (пере-рождение) {born_reborn} · прочих "
              f"{born_n - born_edge - born_reborn}")
    print()
    print("③ РАЗЛИЧИМОСТЬ АДРЕСА (продакшенный `_object_addr`)")
    if same and diff:
        ms_, md = float(np.median(same)), float(np.median(diff))
        print(f"   та же {ms_:+.3f} · разные {md:+.3f} · РАЗЛИЧАЕТ {ms_-md:.3f}"
              f"   (пар {len(same)}/{len(diff)})")
    else:
        print("   — пар не набралось: предметов слишком мало, читать нечего")
    # ⊗⊗ «СКОЛЬКО БЫ ДАЛО МЕСТО В КАДРЕ» ЗДЕСЬ ИЗМЕРИТЬ НЕЛЬЗЯ — ЗАМЕР КРУГОВОЙ. «Та же вещь»
    # определена БЛИЗОСТЬЮ ПОЛОЖЕНИЯ (ближайшая маска следующего кадра), поэтому положение и
    # «различает» её по построению: мерено +0.368 у стоящих и +0.383 у движущихся, то есть одинаково.
    # ⊙ И плечо не то: за 0.06 с машина смещается на 0.050 кадра против 0.018 у стоящей — подвижность
    # на соседних кадрах неразличима в принципе.
    # ⇒ Вопрос ставится иначе (рамка Игоря 08-03): геопозиция — это место В МИРЕ, а не в кадре. У
    # стоящей вещи оно ИНВАРИАНТ при возврате, когда картинка уже другая; у движущейся — шум. Судить
    # это можно только на ВОЗВРАТАХ (`carla_drive_route`, 4 круга), сравнивая адрес одной вещи с
    # разных кругов, и место брать у органа места (0.4 м), а не у центра маски.
    if confs:
        c = np.asarray(confs, dtype=float)
        print()
        print("③bis УВЕРЕННОСТЬ ГРАНЕЙ (медиана · доля почти-немых <0.2)")
        for j, nm in ((0, "форма (доля измеренных углов)"), (1, "цвет (насыщенность)"),
                      (2, "структура (согласие частей)"), (3, "фактура (доля клеток в силуэте)")):
            print(f"   {nm:<34} {np.median(c[:, j]):.3f}   немых {float((c[:, j] < 0.2).mean()):.0%}")
    print()
    print("④ СПОСОБНОСТЬ СТРУКТУРЫ (синтетика)")
    # ⊙ Берётся ИЗ СОСЕДНЕЙ ПРОБЫ, а не переписывается: у сцен и у чтения косинуса не должно быть
    # двух определений — разъехавшись, они молча начнут мерить разное.
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from structure_capability_probe import BLUE, GREEN, RED, cos, scene, sig
    mirror = cos(sig(scene(RED, BLUE)), sig(scene(RED, BLUE, flip=True)))
    colour = cos(sig(scene(RED, BLUE)), sig(scene(GREEN, BLUE)))
    order = cos(sig(scene(RED, BLUE)), sig(scene(BLUE, GREEN)))
    print(f"   зеркало {mirror:+.4f} · цвет {colour:+.4f} · порядок {order:+.4f}"
          f"   ({'PASS' if mirror < 0.9 and colour < 0.9 and abs(colour-order) > 1e-6 else 'FAIL'})")
    print()
    print("⊙ Пары обязательны: масок меньше при РОСТЕ пустых = потеряли; при падении = не дробим.")
    print("⊙ Удержание вверх при различимости вниз = слипание, а не непрерывность.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
