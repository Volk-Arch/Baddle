"""object_as_address_probe — годится ли УЗНАННЫЙ ПРЕДМЕТ как ключ к месту.

Рамка Игоря 07-28: «видеопамять у человека очень дорогая — я сам картинку досконально вспомнить не
могу. Но когда вижу знакомое, узнаю почти точно ⇒ работает не видеопамять, а что-то вроде ХЭШ-СУММЫ
объекта. У меня есть стол; увижу такой же в другом месте — узнаю. Как только узнал объект по
признаковому принципу — определяю МЕСТО сразу, попадаю в граф и вижу, что будет дальше.»

Это переворачивает лестницу карты. Сейчас: сырые фазы кадра → ВИД → место (сторона поворота ⊕
резкость ⊕ два числа) → перегон. Предлагается: признаки → ОБЪЕКТ (инвариантный хэш) → МЕСТО (что
здесь стоит) → перегон. Замеры 07-28 говорят, что нынешняя лестница мертва снизу: вид не узнаёт себя
(0.242 при баре 0.88), место — 0% узнаваний за 23 круга, предсказание перехода вид→вид не несёт
ничего (сюрприз 0.45 при 0.5 = случайность).

Связь место⊗объект УЖЕ построена и измерена (`_lay_episodes`, 0.99 ± 0.19σ на невиданном круге), но
читается ТОЛЬКО в сторону «место → что здесь стоит». Проба спрашивает ОБРАТНОЕ, потому что именно
оно нужно для «узнал стол → знаю, где я»:

  1. СКОЛЬКО объектов вообще получает имя за проезд (без имён ключа нет).
  2. ⊙⊙ ОДНОЗНАЧЕН ЛИ объект как адрес: в скольких РАЗНЫХ видах встречается один и тот же предмет.
     Один-два — предмет и есть адрес места. Десятки — он «дерево вдоль дороги» и не различает ничего.
  3. И обратно: сколько предметов приходится на вид — есть ли у места опознаваемый набор.
  4. ⚠ КОНТРОЛЬ, без которого п.2 обманет: доля предметов, встреченных РОВНО ОДИН раз. Такой
     «адрес» однозначен тривиально и для узнавания бесполезен — он ни разу не повторился.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_as_address_probe.py
"""
import os
import sys
from collections import Counter, defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1200

from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime

    data = os.path.join(_ROOT, "media", "carla_route")
    fp = os.path.join(data, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] нет записи {fp}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths_p = os.path.join(data, "depths.npy")
    depths = np.load(depths_p, mmap_mode="r") if os.path.exists(depths_p) else None
    n = min(FRAMES, len(frames))
    print(f"кадров записи {len(frames)}, беру {n}\n")

    rt = Runtime(auto_load=False)
    view_objs = defaultdict(set)      # вид → какие предметы в нём видели
    obj_views = defaultdict(set)      # предмет → в каких видах встречался
    obj_hits = Counter()
    obj_size = defaultdict(list)      # предмет → его ФИЗИЧЕСКИЕ размеры по встречам
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = np.asarray(depths[i], dtype=float) if depths is not None else None
        try:
            before = set(getattr(rt, "_object_held", None) or ())
            rt.see_object(fr, depth=dp)
            pl = rt.see_place(fr)
            # ⊙⊙ РАЗМЕР — грань, которой у объекта НЕТ: силуэт scale-invariant НАМЕРЕННО (÷mean r),
            # и это верно для вещи в руках, но при езде размер и ЕСТЬ категория (здание ≠ знак ≠
            # столб). Считаю его из того, что уже есть: угловой размер маски × расстояние.
            # ⚠ depth здесь — БЛИЗОСТЬ (не метры), поэтому d ~ 1/nearness, и физический размер
            # ∝ √площадь / близость. Абсолютная шкала не нужна — важен РАЗБРОС внутри одного oid.
            if dp is not None:
                from process.video import _segment_objects
                for m in (_segment_objects(None, dp) or [])[:5]:
                    mm = np.asarray(m, dtype=bool)
                    if mm.sum() < 16:
                        continue
                    near = float(np.median(dp[mm]))
                    if near <= 1e-6:
                        continue
                    sz = float(np.sqrt(mm.sum())) / near
                    for oid in (set(getattr(rt, "_object_held", None) or ()) - before) or \
                               set(getattr(rt, "_object_held", None) or ()):
                        obj_size[oid].append(sz)
        except Exception as e:
            print(f"  [SKIP] тракт не пошёл на кадре {i}: {e}")
            return 1
        view = (pl or {}).get("view")
        held = getattr(rt, "_object_held", None) or set()
        for oid in held:
            obj_hits[oid] += 1
            if view:
                view_objs[view].add(oid)
                obj_views[oid].add(view)

    named = getattr(rt, "_object_named", None) or {}
    print(f"  ПРЕДМЕТОВ узнано: {len(obj_hits)} · из них С ИМЕНЕМ: {len(named)}")
    print(f"  ВИДОВ с предметами: {len(view_objs)}")
    if not obj_views:
        print("  ⚠ ни одной пары предмет⊗вид — ключа нет, дальше мерить нечего")
        return 1

    spread = np.array([len(v) for v in obj_views.values()], dtype=float)
    once = float(np.mean([obj_hits[o] <= 1 for o in obj_views]))
    repeat = {o: v for o, v in obj_views.items() if obj_hits[o] > 1}
    spread_r = np.array([len(v) for v in repeat.values()], dtype=float) if repeat else np.zeros(1)
    per_view = np.array([len(v) for v in view_objs.values()], dtype=float)

    print(f"\n  ⊙ ОДНОЗНАЧЕН ЛИ ПРЕДМЕТ КАК АДРЕС — в скольких видах встречается один предмет:")
    print(f"      все предметы:      медиана {np.median(spread):.1f} · 90-й {np.percentile(spread, 90):.1f}"
          f" · макс {spread.max():.0f}")
    print(f"      ⚠ встречен ОДНАЖДЫ: {once:.0%} — их однозначность тривиальна и бесполезна")
    print(f"      ПОВТОРНЫЕ (>1 раза): {len(repeat)} шт · медиана {np.median(spread_r):.1f}"
          f" · 90-й {np.percentile(spread_r, 90):.1f}")
    verdict = ("АДРЕС" if len(repeat) >= 5 and np.median(spread_r) <= 3
               else "не адрес — повторный предмет разбросан по видам" if len(repeat) >= 5
               else "не разрешается: повторных предметов почти нет")
    print(f"      → {verdict}")
    print(f"\n  ⊙ ЕСТЬ ЛИ У ВИДА НАБОР — предметов на вид: медиана {np.median(per_view):.1f}"
          f" · макс {per_view.max():.0f}")
    top = sorted(repeat.items(), key=lambda kv: -obj_hits[kv[0]])[:5]
    if top:
        print("\n  самые частые повторные предметы (сколько кадров · в скольких видах):")
        for o, vs in top:
            print(f"      {str(o)[:28]:<30} {obj_hits[o]:>4} кадров · {len(vs):>3} видов")

    # ⊙⊙⊙ ПЕРЕВОРОТ: предмет плох как УКАЗАТЕЛЬ на вид (он держится в кадре, пока едешь мимо, и
    # попадает в несколько подряд идущих видов) — но именно поэтому он СКЛЕИВАЕТ виды, которые
    # принадлежат одному месту. Виды дробят место на почти-дубликаты (узнаются 79%, путаются с
    # соседом 0.86); общий предмет собирает их обратно. Место тогда — не кадр и не поворот, а
    # КЛАСТЕР ВИДОВ, разделяющих набор вещей: chunk of chunks, и склейка ДИСКРЕТНАЯ («здесь стоит
    # то же самое»), без порога по сходству картинок, который и не работает.
    # Считаю два способа собрать: связные компоненты (любой общий предмет) и кластеры по Jaccard
    # (доля общих предметов ≥ 0.5) — первый рискует схлопнуть всё в одно через «дерево вдоль
    # дороги», второй требует настоящего совпадения набора.
    views = sorted(view_objs)
    parent = {v: v for v in views}

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            if view_objs[a] & view_objs[b]:
                _union(a, b)
    comps = Counter(_find(v) for v in views)
    parent2 = {v: v for v in views}
    parent, _sv = parent2, parent

    def _find2(a):
        while parent2[a] != a:
            parent2[a] = parent2[parent2[a]]; a = parent2[a]
        return a
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            inter = len(view_objs[a] & view_objs[b])
            uni = len(view_objs[a] | view_objs[b]) or 1
            if inter / uni >= 0.5:
                ra, rb = _find2(a), _find2(b)
                if ra != rb:
                    parent2[ra] = rb
    comps2 = Counter(_find2(v) for v in views)
    print(f"\n  ⊙⊙⊙ ВИДЫ, СКЛЕЕННЫЕ ПРЕДМЕТАМИ (место = кластер видов с общими вещами):")
    print(f"      любой общий предмет:      {len(comps)} мест из {len(views)} видов"
          f" · крупнейшее {max(comps.values())} видов")
    print(f"      совпадение НАБОРА (J≥0.5): {len(comps2)} мест · крупнейшее {max(comps2.values())} видов")
    print(f"      → {'ЕСТЬ СТРУКТУРА' if 2 <= len(comps2) <= len(views) * 0.6 else 'схлопывается или не склеивает'}")

    # ⊙⊙⊙ ЧЕГО НЕ ХВАТАЕТ ГРАНЯМ: под одним адресом могут стоять вещи РАЗНОГО РАЗМЕРА. Чанк объекта
    # = форма ⊕ цвет ⊕ текстура ⊕ структура, и силуэт scale-invariant НАМЕРЕННО — для стола верно,
    # при езде губительно (Igor: «при езде объекты — это классификация того, что я хорошо различаю:
    # строение, светофор, перекрёсток»). Биология держит реальный размер отдельной осью (Konkle &
    # Oliva: крупные и мелкие различаются в вентральном потоке даже топографически).
    # Мерю разброс размера ВНУТРИ одного oid: если он кратный — под адресом слиплись разные вещи,
    # и размер добавит различимости. Если разброс мал — дело не в нём.
    # ⊙⊙⊙ МЕСТО КАК ЧАНК ОКНА ВЕЩЕЙ — «относительный адрес», рождённый чанкером, а не моими
    # пересечениями множеств. Смотрю, СКОЛЬКО их выпало и УЗНАЮТСЯ ли они (durable-вес растёт при
    # повторной встрече — то же «крепнет повторами», что у видов).
    pbt = getattr(rt, "_place_by_things", None)
    if pbt is not None:
        dur = getattr(pbt, "_durable_chunks", None) or {}
        wts = [float(v[1]) for v in dur.values()]
        members = [len(v or ()) for v in (getattr(pbt, "_chunk_src", None) or {}).values() if v]
        print(f"\n  ⊙⊙ МЕСТО = ЧАНК ОКНА ВЕЩЕЙ: чанков {len(dur)}"
              + (f" · вещей внутри: медиана {np.median(members):.1f}" if members else "")
              + (f" · вес: медиана {np.median(wts):.2f} · макс {max(wts):.2f}" if wts else ""))
        if wts:
            deep = sum(1 for w in wts if w > 1.0)
            print(f"      УЗНАННЫХ ПОВТОРНО (вес > 1): {deep} из {len(wts)}"
                  f"   → {'КРЕПНУТ ПОВТОРАМИ' if deep >= 2 else 'каждое место встречено ОДИН раз'}")
        # ⊙⊙ И МАРШРУТ НА НЁМ: преемственность между местами-по-вещам. Старый этаж давал familiarity
        # ровно 0.000 (места не узнают себя), поэтому «что дальше» спрашивали у цепочки одноразовых
        # узлов. Здесь узлы повторяются — значит счёт переходов есть что считать.
        edges = getattr(rt, "_place_things_edges", None) or {}
        n_edges = sum(len(v) for v in edges.values())
        print(f"      МАРШРУТ по местам-вещам: узлов с переходами {len(edges)} · рёбер {n_edges}"
              f" · familiarity {float(getattr(rt, '_place_things_fam', 0.0)):.3f}"
              f" · ждёт дальше: {getattr(rt, '_place_things_expect', None) is not None}")
        multi = sum(1 for v in edges.values() if len(v) > 1)
        print(f"      узлов с НЕСКОЛЬКИМИ преемниками: {multi}"
              f"   → {'предсказание не тривиально' if multi else 'у каждого узла один преемник — предсказание даром'}")

    sized = {o: np.array(v) for o, v in obj_size.items() if len(v) >= 4}
    if sized:
        ratios = np.array([float(np.percentile(v, 90) / max(np.percentile(v, 10), 1e-9))
                           for v in sized.values()])
        print(f"\n  ⊙ РАЗБРОС ФИЗИЧЕСКОГО РАЗМЕРА ВНУТРИ ОДНОГО АДРЕСА ({len(sized)} предметов):")
        print(f"      90-й/10-й перцентиль: медиана {np.median(ratios):.1f}× · "
              f"максимум {ratios.max():.1f}×")
        print(f"      → {'РАЗМЕР РАЗЛИЧАЕТ — под адресом слиплись разные вещи' if np.median(ratios) >= 2.0 else 'разброс мал — размер не спасёт'}")
        allsz = np.concatenate(list(sized.values()))
        print(f"      размеры между предметами: медиана {np.median(allsz):.2f} · "
              f"10-й {np.percentile(allsz, 10):.2f} · 90-й {np.percentile(allsz, 90):.2f}"
              f"  (различие между вещами {np.percentile(allsz, 90) / max(np.percentile(allsz, 10), 1e-9):.1f}×)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
