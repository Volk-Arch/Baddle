"""route_by_things_probe — предсказывает ли маршрут, проложенный по МЕСТАМ-ПО-ВЕЩАМ.

Место теперь — чанк скользящего окна объектов (Igor 07-28: «место по вещам это не координаты, а
относительный адрес относительно других объектов; при езде chunk постепенно меняется — часть уходит,
часть новая»). На одном проходе записи оно узнаёт себя (5 чанков из 13 крепнут повторами), тогда как
старый этаж мест — «сторона поворота ⊕ резкость ⊕ два числа» — даёт 0% узнаваний за 23 круга.

Но узнавать себя и ПРЕДСКАЗЫВАТЬ — разные вещи, и одного прохода мало: `familiarity` вышла 0.000
просто потому, что повторных проездов почти не было. Поэтому гейт устроен как у `ahead_probe`:
**ранние круги учат, последний спрашивает** — иначе «узнал» значит «помню кадр, который только что
положил».

Печатает:
  · сколько мест родилось и сколько узнаётся повторно;
  · ПОПАДАНИЕ «что дальше» на последнем круге — argmax преемника против того, что реально пришло;
  · ⚠ КОНТРОЛЬ, без которого попадание пусто: СЛУЧАЙНОЕ место из известных. Маршрут, пройденный в
    одну сторону, вознаграждает любую догадку вперёд, и половина утренних «90%» была ровно этим —
    у каждого узла был единственный преемник, и argmax называл его даром;
  · сколько узлов имеют БОЛЕЕ ОДНОГО преемника — если ни одного, предсказание тривиально по
    построению, и никакой процент не считается.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/route_by_things_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_route"))

from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime

    fp = os.path.join(DATA, "frames.npy")
    pp = os.path.join(DATA, "poses.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        print(f"  [SKIP] нет записи с позами в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    poses = np.load(pp)
    dpath = os.path.join(DATA, "depths.npy")
    depths = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    n = min(len(frames), len(lap))
    print(f"кадров {n} · кругов {len(laps)} {laps}\n")
    if len(laps) < 2:
        print("  [SKIP] запись в ОДИН круг — предсказанию негде сбыться, гейт не применим")
        return 1

    from collections import defaultdict
    rt = Runtime(auto_load=False)
    walk = []                                  # (круг, место) по мере смены
    dwell_at = []                              # кадр, на котором место сменилось
    obj_laps = defaultdict(set)                # предмет → на каких кругах виден
    place_laps = defaultdict(set)              # место → на каких кругах активно
    # ⊙⊙⊙ ЧЕМ ИМЕННО ОТВЕТИЛ НОСИТЕЛЬ — резонансом или запасным путём. Место читается так:
    #   узнать (superpose окна → settle → nearest); если попал в durable — это оно,
    #   ИНАЧЕ взять то, что только что углубилось/родилось.
    # Пока не знаешь, какая ветвь дала ответ, «место сменилось» ничего не значит: смена ветви выглядит
    # точно так же, как смена места. Оборачиваю сам `recognize`, а не повторяю его в пробе — иначе
    # мерил бы СВОЙ вариант органа (молчаливый стык).
    rec_log: list = []

    def _instrument(bc):
        _orig = bc.track

        def _rec(phases, *a, **k):
            hit, sc = _orig(phases, *a, **k)
            rec_log.append((hit, float(sc), bool(hit is not None and hit in bc._durable_chunks),
                            float(k.get("change", 1.0))))
            return hit, sc
        bc.track = _rec

    # ⊙⊙⊙ ПОЧЕМУ РОЖДАЕТСЯ НОВОЕ МЕСТО ТАМ, ГДЕ УЖЕ БЫЛ. Чанкер, закрывая окно, сверяет сложившийся
    # чанк с durable-набором по ВЫУЧЕННОЙ ширине бассейна и либо углубляет, либо минтит новый. Если
    # промах ложится ВПЛОТНУЮ к бару — виновата ширина. Если далеко — состав окна не инвариантен к
    # проезду, и бар крутить бессмысленно (ровно этим вчера закрылся старый этаж мест: 0.242 при
    # баре 0.88, «чуть-чуть не дотянул» 0%).
    minted: list = []
    win_log: list = []
    reg_walk: list = []                        # РАЙОН по мере смены — грубый ответ «где я»
    reg_at: list = []

    def _mint_watch(pbt, before_keys, before_ph):
        for k, e in pbt._durable_chunks.items():
            if k in before_keys or not before_ph:
                continue
            cph = np.asarray(e[0], dtype=float)
            sims = {d: float(np.cos(cph - np.asarray(p)).mean()) for d, p in before_ph.items()}
            bd = max(sims, key=sims.get)
            minted.append((sims[bd], float(pbt._durable_chunks[bd][3])))   # (лучшее сходство, ЕГО бар)

    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = np.asarray(depths[i], dtype=float) if depths is not None else None
        _p0 = getattr(rt, "_place_by_things", None)
        _bk = set(_p0._durable_chunks) if _p0 is not None else set()
        _bp = {k: np.asarray(v[0], dtype=float).copy()
               for k, v in _p0._durable_chunks.items()} if _p0 is not None else {}
        _held_prev = set(getattr(rt, "_object_held", None) or ())
        rt.see_object(fr, depth=dp)
        if _p0 is not None:
            _mint_watch(_p0, _bk, _bp)
        # ⊙⊙ СКОЛЬЗИТ ЛИ ОКНО ВООБЩЕ. `change` вырождена в обе стороны — ноль значит и «состав держится»,
        # и «держать нечего», единица — и «сменилось всё», и «в кадре одна новая вещь». Размер множества
        # ⊕ перекрытие соседних кадров разделяют эти случаи, а без них любой вывод про окно повиснет.
        _held_now = set(getattr(rt, "_object_held", None) or ())
        _u = len(_held_prev | _held_now)
        win_log.append((len(_held_now), len(_held_prev & _held_now) / _u if _u else float("nan")))
        _pbt0 = getattr(rt, "_place_by_things", None)
        if _pbt0 is not None and not getattr(_pbt0, "_instrumented", False):
            _instrument(_pbt0)
            _pbt0._instrumented = True
        rt.see_place(fr)
        for o in (getattr(rt, "_object_held", None) or ()):
            obj_laps[o].add(int(lap[i]))
        _rg = getattr(rt, "_region_now", None)
        if _rg is not None and (not reg_walk or reg_walk[-1] != _rg):
            reg_walk.append(_rg)
            reg_at.append(i)
        cur = getattr(rt, "_place_things_last", None)
        if cur is not None:
            place_laps[cur].add(int(lap[i]))
        if cur is not None and (not walk or walk[-1][1] != cur):
            walk.append((int(lap[i]), cur))
            dwell_at.append(i)

    pbt = getattr(rt, "_place_by_things", None)
    dur = getattr(pbt, "_durable_chunks", None) or {}
    wts = [float(v[1]) for v in dur.values()]
    deep = sum(1 for w in wts if w > 1.0)
    edges = getattr(rt, "_place_things_edges", None) or {}
    multi = sum(1 for v in edges.values() if len(v) > 1)
    print(f"  МЕСТ (чанков окна вещей): {len(dur)} · узнаны повторно {deep}")
    print(f"  граф: узлов с переходами {len(edges)} · рёбер {sum(len(v) for v in edges.values())}"
          f" · с НЕСКОЛЬКИМИ преемниками {multi}")
    if not multi:
        print("  ⚠ у каждого узла ОДИН преемник — предсказание тривиально, процент не считается")

    # ── попадание на ПОСЛЕДНЕМ круге, с графом, выученным до него ──
    last = laps[-1]
    early = [(l, p) for l, p in walk if l < last]
    tail = [(l, p) for l, p in walk if l == last]
    learned: dict = {}
    for (_, a), (_, b) in zip(early, early[1:]):
        learned.setdefault(a, {})[b] = learned.setdefault(a, {}).get(b, 0.0) + 1.0
    keys = list(dur) or [None]
    rng = np.random.default_rng(0)
    hit = tot = 0
    rnd = 0.0
    for (_, a), (_, b) in zip(tail, tail[1:]):
        succ = learned.get(a) or {}
        if not succ:
            continue
        tot += 1
        hit += int(max(succ, key=succ.get) == b)
        rnd += float(np.mean([rng.choice(keys) == b for _ in range(200)]))
    print(f"\n  ПОСЛЕДНИЙ КРУГ: переходов с выученным преемником {tot} из {max(0, len(tail) - 1)}")
    if tot:
        print(f"    попадание «что дальше»: {hit}/{tot} = {hit / tot:.0%}"
              f"   против СЛУЧАЙНОГО места {rnd / tot:.0%}")
        print(f"    → {'НЕСЁТ' if hit / tot > max(0.3, 3 * rnd / tot) else 'не отличается от случайного'}")
    else:
        print("    [SKIP] на последнем круге не встретилось ни одного выученного места")

    # ⊙⊙⊙ ПЕРЕЖИВАЕТ ЛИ УЗНАВАНИЕ КРУГ — вопрос, который решает всё. Место собрано из oid; если сами
    # ПРЕДМЕТЫ не узнаются на следующем проезде, окно будет другим, и место родится новым, сколько
    # его ни строй. «Узнан повторно» ВНУТРИ круга (подряд идущие похожие окна) и «узнан ЧЕРЕЗ круг» —
    # разные утверждения, и первое ничего не обещает про второе.
    # ⊙⊙⊙ А ПОВТОРЯЕТСЯ ЛИ САМ ПОРЯДОК — вопрос, который решает, чей это провал. Узнавание места и
    # предсказуемость маршрута — РАЗНЫЕ способности: оба грубых гейта подняли узнавание (60% через
    # круг) и не сдвинули предсказание (0 из 6). Если один и тот же переход почти не встречается на
    # РАЗНЫХ кругах, предсказывать нечего в самих данных — это свойство ЗАПИСИ, а не носителя.
    from collections import Counter as _C
    tr_laps: dict = {}
    for (la, a), (_lb, b) in zip(walk, walk[1:]):
        tr_laps.setdefault((a, b), set()).add(la)
    rep = sum(1 for v in tr_laps.values() if len(v) > 1)
    rate = rep / max(1, len(tr_laps))
    # ⚠ Бар ЗДЕСЬ БЫЛ АБСОЛЮТНЫМ СЧЁТОМ (`rep >= 3`) и переворачивался от объёма записи: 2 из 31 = 6%
    # печатались как «не повторяется», 3 из 57 = 5% — как «повторяется». Доля ⊕ КОНТРОЛЬ: тот же состав
    # мест на тех же кругах, порядок ПЕРЕМЕШАН. Он ловит то, что счёт не ловит вовсе — при малом числе
    # мест на круг совпадения набегают сами.
    by_lap: dict = {}
    for l, p in walk:
        by_lap.setdefault(l, []).append(p)
    srng = np.random.default_rng(1)
    ctl = []
    for _ in range(200):
        t: dict = {}
        for l, seq in by_lap.items():
            s = list(seq)
            srng.shuffle(s)
            for a, b in zip(s, s[1:]):
                t.setdefault((a, b), set()).add(l)
        ctl.append(sum(1 for v in t.values() if len(v) > 1) / max(1, len(t)))
    cr = float(np.mean(ctl))
    print(f"\n  ⊙ ПОВТОРЯЕТСЯ ЛИ ПОРЯДОК: переходов всего {len(tr_laps)} · "
          f"встречены более чем на ОДНОМ круге {rep} ({rate:.0%})"
          f"   против ПЕРЕМЕШАННОГО порядка {cr:.0%}")
    per_lap = _C(l for l, _p in walk)
    print(f"      мест пройдено по кругам: {dict(sorted(per_lap.items()))}")
    # ⚠⚠ И ЧЕЙ ЭТО ПРОВАЛ — вопрос, на который нельзя отвечать из головы. «Порядок не повторяется» может
    # значить «запись такая» ИЛИ «носитель такой», и разница в том, ПОВТОРЯЕТСЯ ЛИ ПУТЬ ФИЗИЧЕСКИ. Это
    # единственное место пробы, где ground truth уместен: он не судит узнавание, он судит ЗАПИСЬ.
    # (07-28 вывод «причина в ДАННЫХ» был сделан БЕЗ этой проверки и оказался неверен: круги ложатся
    # друг на друга с медианой 0.21 м.)
    _a = poses[lap == laps[1]][:, :2]
    _b = poses[lap == last][:, :2]
    _d = np.sqrt(((_b[:, None, :] - _a[None, :, :]) ** 2).sum(-1)).min(1)
    _same = float(np.median(_d))
    print(f"      ⊙ путь ФИЗИЧЕСКИ: последний круг отстоит от второго на {_same:.2f} м (медиана),"
          f" {float(np.percentile(_d, 90)):.2f} м (90-й)")
    if rate > max(0.2, 2 * cr):
        print("      → ПОРЯДОК ПОВТОРЯЕТСЯ — предсказывать есть что")
    elif _same < 3.0:
        print("      → ПОРЯДОК НЕ ПОВТОРЯЕТСЯ, А ПУТЬ — ПОВТОРЯЕТСЯ ⇒ это провал НОСИТЕЛЯ, не записи")
    else:
        print("      → ПОРЯДОК НЕ ПОВТОРЯЕТСЯ, и путь тоже — записью тут судить нельзя")

    # ⊙⊙⊙ ГДЕ ИМЕННО РВЁТСЯ ЦЕПЬ — «порядок не повторяется» ещё не диагноз. Два разных заболевания:
    # ① места узнаются, но идут в ДРУГОМ порядке (тогда виноват маршрут/вождение), ② между знакомыми
    # вклиниваются НОВОРОЖДЁННЫЕ (состав ещё дробится — тогда виноват уровень мест). Лечатся врозь.
    first_lap: dict = {}
    for l, p in walk:
        first_lap.setdefault(p, l)
    kinds = _C()
    for (la, a), (_lb, b) in zip(walk, walk[1:]):
        if la != last:
            continue
        if first_lap[a] == last or first_lap[b] == last:
            kinds["новорождённое звено"] += 1
        elif b in (learned.get(a) or {}):
            kinds["оба старые, переход ЗНАКОМ"] += 1
        else:
            kinds["оба старые, переход НОВЫЙ"] += 1
    tt = sum(kinds.values())
    print(f"\n  ⊙ ПОСЛЕДНИЙ КРУГ, из чего сложены его {tt} переходов:")
    for k in ("оба старые, переход ЗНАКОМ", "оба старые, переход НОВЫЙ", "новорождённое звено"):
        print(f"      {k:<28} {kinds[k]:3d}  ({kinds[k] / max(1, tt):.0%})")
    fresh_n = sum(1 for p in set(pp for l, pp in walk if l == last) if first_lap[p] == last)
    print(f"      мест, впервые рождённых на ПОСЛЕДНЕМ круге: {fresh_n}"
          f" из {len(set(pp for l, pp in walk if l == last))}")

    # ⊙⊙ СКОЛЬКО ЖИВЁТ МЕСТО. «Переход» засчитывается всякий раз, когда резонанс ответил ДРУГИМ
    # аттрактором, — а если ответ мигает между соседями внутри одного куска дороги, последовательность
    # это ДРЕБЕЗГ, и «оба старые, переход новый» объясняется без всякой карты. Дребезг и настоящая
    # смена места различаются здесь и больше нигде.
    if len(dwell_at) >= 2:
        _dw = np.diff(np.asarray(dwell_at + [n]))
        print(f"\n  ⊙ СКОЛЬКО ЖИВЁТ МЕСТО (кадров подряд): медиана {np.median(_dw):.0f} ·"
              f" квартили {np.percentile(_dw, 25):.0f}/{np.percentile(_dw, 75):.0f} ·"
              f" максимум {_dw.max():.0f}")
        print(f"      мест, проживших ≤2 кадра: {int((_dw <= 2).sum())} из {len(_dw)}"
              f" ({(_dw <= 2).mean():.0%})   ⇒ {'ДРЕБЕЗГ' if (_dw <= 2).mean() > 0.4 else 'смены разрежены'}")

    # …и ПИНГ-ПОНГ: A → B → A за три шага. Возврат — подпись НЕРЕШЁННОГО ВЫБОРА между двумя близкими
    # аттракторами (одно место, названное дважды), а не подпись пути; настоящая дорога так не ходит.
    pong = sum(1 for (_, a), (_, _b), (_, c) in zip(walk, walk[1:], walk[2:]) if a == c)
    print(f"      из них ВОЗВРАТОВ A→B→A: {pong} из {max(1, len(walk) - 2)}"
          f" ({pong / max(1, len(walk) - 2):.0%})")
    # ⊙⊙⊙ И ЧТО ЭТО ЗА ВОЗВРАТЫ — две ПРОТИВОПОЛОЖНЫЕ болезни, которые нельзя лечить наугад:
    #   · A и B заложены в паре метров ⇒ ОДНО место расщепилось надвое, мигание неизбежно, лечится
    #     слиянием почти-дублей;
    #   · A и B заложены в разных концах маршрута ⇒ поле путает ДАЛЁКИЕ места, и виноват признак или
    #     глубина бассейнов.
    # Позы берутся как эталон ЗАПИСИ (где место было заложено), а не как судья узнавания.
    born_at: dict = {}
    for (_l, p), fi in zip(walk, dwell_at):
        born_at.setdefault(p, fi)
    d_pong = []
    for (_la, a), (_lb, b), (_lc, c) in zip(walk, walk[1:], walk[2:]):
        if a != c or a not in born_at or b not in born_at:
            continue
        pa, pb = poses[born_at[a], :2], poses[born_at[b], :2]
        d_pong.append(float(np.hypot(*(pa - pb))))
    if d_pong:
        dp_ = np.asarray(d_pong)
        print(f"      расстояние между МЕСТАМИ ЗАКЛАДКИ у возвратов: медиана {np.median(dp_):.1f} м ·"
              f" квартили {np.percentile(dp_, 25):.1f}/{np.percentile(dp_, 75):.1f} м")
        print(f"      → {'СОСЕДИ — одно место расщеплено надвое, лечить слиянием почти-дублей' if np.median(dp_) < 15.0 else 'ДАЛЁКИЕ — поле путает разные места, дело в признаке/глубине бассейнов'}")
    if rec_log:
        _ans = sum(1 for _h, _s, _d, _c in rec_log if _d)
        _sc = np.asarray([s for _h, s, _d, _c in rec_log])
        print(f"  ⊙ РЕЗОНАНС: спрошен {len(rec_log)} раз · ответил ИЗВЕСТНЫМ МЕСТОМ {_ans}"
              f" ({_ans / len(rec_log):.0%}) · остальное ушло в запасной путь «что углубилось»")
        print(f"      overlap ответа: медиана {np.median(_sc):.3f} · квартили"
              f" {np.percentile(_sc, 25):.3f}/{np.percentile(_sc, 75):.3f}")
        # …и САМА ВЕЛИЧИНА «сколько сменилось». Она правит тягу перцепта, а значит любой вывод про
        # стояние поля держится на ней. Если она почти всегда 1.0, то «поле стоит между кадрами» —
        # утверждение, которое ни разу не проверялось: тяга полная каждый кадр.
        _ch = np.asarray([c for _h, _s, _d, c in rec_log])
        print(f"  ⊙ СМЕНА СОСТАВА (`change`, она же тяга перцепта): медиана {np.median(_ch):.3f} ·"
              f" квартили {np.percentile(_ch, 25):.3f}/{np.percentile(_ch, 75):.3f} ·"
              f" кадров с ПОЛНОЙ сменой (≥0.99): {int((_ch >= 0.99).sum())} ({(_ch >= 0.99).mean():.0%})")

    if win_log:
        _sz = np.asarray([s for s, _o in win_log], dtype=float)
        _ov = np.asarray([o for _s, o in win_log], dtype=float)
        _ov = _ov[~np.isnan(_ov)]
        print(f"\n  ⊙ ОКНО ВЕЩЕЙ: держится {np.median(_sz):.0f} вещей (квартили"
              f" {np.percentile(_sz, 25):.0f}/{np.percentile(_sz, 75):.0f}) ·"
              f" кадров с ПУСТЫМ окном {int((_sz == 0).sum())} ({(_sz == 0).mean():.0%})")
        print(f"      перекрытие с прошлым кадром: медиана {np.median(_ov):.2f} ·"
              f" кадров, где не совпало НИЧЕГО: {int((_ov == 0).sum())} ({(_ov == 0).mean():.0%})")
        print(f"      → {'ОКНО СКОЛЬЗИТ' if np.median(_ov) > 0.5 else 'ОКНО НЕ СКОЛЬЗИТ, А ПОДМЕНЯЕТСЯ — место собирать не из чего'}")

    # ⊙⊙⊙ ПОДНЯЛАСЬ ЛИ СПИРАЛЬ НАД МЕСТАМИ. Рамка Игоря 07-29: «километр подряд это то самое место,
    # потому что это один населённый пункт — понятие места ОТНОСИТЕЛЬНО; две дороги на даче не
    # отличаются, различает только понимание себя в пространстве: планета, город, округ». В терминах
    # субстрата это ВЛОЖЕННОСТЬ, а не координата, и аппарат для неё уже есть — чанкер рекурсивен и
    # матчит только внутри своего уровня. Вопрос, который надо задать ПЕРЕД стройкой: родился ли
    # второй этаж сам? Если L2 ровно ноль — этаж района пуст, и «карта местности» отсутствует именно
    # как рунг, а не как признак.
    if dur:
        _l2 = sum(1 for e in dur.values()
                  if any(str(mk).startswith("chunk:") for mk, _ in (e[2] or ())))
        print(f"\n  ⊙ ЭТАЖИ КАРТЫ: мест (L1) {len(dur) - _l2} · РАЙОНОВ (L2, члены — сами места) {_l2}")
        print(f"      → {'спираль ПОДНЯЛАСЬ над местами' if _l2 else 'спираль НЕ поднялась — рунга «район» не существует, место решается только локальной внешностью'}")
        if reg_walk:
            _rd = np.diff(np.asarray(reg_at + [n]))
            _uniq = len(set(reg_walk))
            print(f"      РАЙОН как ответ «где я»: сменился {len(reg_walk) - 1} раз ·"
                  f" различных {_uniq} · держится медиану {np.median(_rd):.0f} кадров"
                  f" (максимум {_rd.max():.0f})")
            _pl_med = float(np.median(np.diff(np.asarray(dwell_at + [n])))) if len(dwell_at) >= 2 else 1.0
            print(f"      → {'район ДЕРЖИТСЯ дольше места' if np.median(_rd) > 2 * max(1.0, _pl_med) else 'район меняется НЕ медленнее места — рунг не даёт грубого ответа'}")

    if minted:
        _s = np.asarray([s for s, _b in minted])
        _gap = np.asarray([b - s for s, b in minted])
        print(f"\n  ⊙ РОЖДЕНИЕ НОВОГО МЕСТА: минтов {len(minted)} ·"
              f" сходство с ближайшим известным медиана {np.median(_s):.3f}"
              f" (90-й {np.percentile(_s, 90):.3f})")
        print(f"      НЕДОБОР ДО ЕГО БАРА: медиана {np.median(_gap):.3f} ·"
              f" минтов, промахнувшихся меньше чем на 0.05: {int((_gap < 0.05).sum())}"
              f" ({(_gap < 0.05).mean():.0%})")
        print(f"      → {'ПРОМАХ У БАРА — виновата ширина бассейна' if (_gap < 0.05).mean() > 0.3 else 'ПРОМАХ ДАЛЕКО ОТ БАРА — состав окна не инвариантен, бар крутить бессмысленно'}")

    o_multi = sum(1 for v in obj_laps.values() if len(v) > 1)
    p_multi = sum(1 for v in place_laps.values() if len(v) > 1)
    print(f"\n  ⊙ ПЕРЕНОС ЧЕРЕЗ КРУГ:")
    print(f"      предметов, виденных более чем на ОДНОМ круге: {o_multi} из {len(obj_laps)}"
          f"   ({o_multi / max(1, len(obj_laps)):.0%})")
    print(f"      мест, активных более чем на ОДНОМ круге:      {p_multi} из {len(place_laps)}"
          f"   ({p_multi / max(1, len(place_laps)):.0%})")
    print(f"      → {'узнавание ПЕРЕЖИВАЕТ круг' if o_multi >= max(3, 0.2 * len(obj_laps)) else 'узнавание НЕ переживает круг — корень ниже, в объектах'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
