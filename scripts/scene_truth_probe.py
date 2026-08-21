"""scene_truth — СУДЬЯ ЗРЕНИЯ, А НЕ ЕЗДЫ. Что сцена знает о мире против того, что в мире есть.

⚠⚠⚠⚠ ПОВОД (рамка Игоря 08-16): «мерять надо то, что будет использоваться для вождения, а не
вождение через зрение мерять». Весь день зрение судилось ЭТАЛОНОМ ЕЗДЫ — 700 кадров × 10 сидов,
где в цепь входят руль, педаль, вигор, разведка и сцепление мира. Такой судья отвечает шумом
больше эффекта: два прогона ОДНОГО кода дали corr +0.175 и −0.524. Здесь судится сам орган.

## ЧТО МЕРЯЕТСЯ

Относительная ошибка дальности `|z − истина| / истина` по НАПРАВЛЕНИЯМ, и она разложена по двум
базам одной операции, потому что складываются они по уверенности и спорить с ними надо порознь:

    ПАРА   — два глаза, один миг, база постоянна   ⇒ ошибка обязана РАСТИ с дальностью
    ХОД    — один глаз, два мига, база = проезд    ⇒ ошибка обязана ПАДАТЬ с проездом

⊙ Истина берётся у мира и ТОЛЬКО как судья: во вход субстрата она не идёт ни на одном шаге
(даровая глубина переворачивает вердикты — правило дома).
⚠ Дальние направления (`истина ≥ 0.95·Z_MAX`) исключены: там истина упирается в потолок канала
и мерилась бы граница, а не орган.

## ⊗⊗⊗⊗ КТО ВЕДЁТ МАШИНУ — ЧАСТЬ ВОПРОСА, И ПЕРВАЯ РЕДАКЦИЯ ОТДАЛА РУЛЬ ПОДСУДИМОМУ

Проба кормила мир СОБСТВЕННЫМИ командами субстрата, то есть путь заезда выбирало то самое зрение,
которое судится. Мерено 08-17: после починки руля машина поехала (скорость 0.02 → 1.70), сцена
сменилась целиком, и «ошибка дальности 19.5% → 22.4%» была СМЕНОЙ МИРА, а не регрессом органа —
дальняя полоса 13.6% → 37.4% просто потому, что стоящая машина смотрит в одно, а едущая в другое.
⇒ Всякая правка зрения меняет руль, руль меняет маршрут, маршрут меняет содержимое кадров: прибор
мерил бы РАЗНЫЕ МИРЫ и называл разницу качеством зрения.

⊙ Лечится ХАРНЕССОМ, а не порогом: машину ведёт опорный водитель пробы, и обе ветки видят ОДИН
маршрут. Он без подобранных чисел — обе величины мир уже нормировал сам:

    steer = clip(nav_hint − car_x, ±1)      `car_x` в долях полуширины дороги, `nav_hint` в долях
                                            прямого угла на дальности видимого

⚠ Газ остаётся ЧИСЛОМ ХАРНЕССА (`ST_THR`), и это объявляется вслух, а не прячется: постоянный темп
нужен, чтобы у ХОДА (второй базы) была одинаковая опора в обеих ветках.
⚠⚠ Числа этого прибора ДО 08-17 сняты в другом режиме и с ним не сравниваются.

## ⑦ ЧЕСТНОСТЬ ПРИТЯЗАНИЯ — ПРЕ-РЕГИСТРАЦИЯ 08-18, НАПИСАНА ДО ПРОГОНА (узел B роадмапа)

Вопрос узла: орган не дотягивается и МОЛЧИТ об этом. Ошибка сама по себе на это не отвечает — она
говорит, ЧТО он ошибся, а не ЗНАЛ ЛИ он об этом. Отвечает СВЯЗЬ ошибки с притязанием, и притязаний
у канала ДВА, разной природы:

    `conf`   0..1, «чему верить» — согласие двух источников либо ранг когерентности ПО КАДРУ
    `σ`      ошибка канала в единицах близости — величина АБСОЛЮТНАЯ (`1/√Σp`)

  ⑦a ошибка обязана ПАДАТЬ с ростом `conf`. Плоско ⇒ притязание пусто и потребитель обманут.
  ⑦b ошибка обязана РАСТИ с ростом `σ`. Плоско ⇒ пуста и абсолютная половина, и тогда «не знаю»
     не существует НИГДЕ, а не только на входе потребителя.
  ⑦c доля клеток с `conf` РОВНО 1.0 — это подпись УМОЛЧАНИЯ, а не измерения: и сцена
     (`feed_sampled`), и поле (`_intake_step`) при отсутствии/несовпадении формы ставят полную
     уверенность. Велика доля ⇒ спор идёт не о формуле уверенности, а о том, что её никто не подал.
  ⑦d «уверенная ложь»: доля клеток, где `conf ≥ 0.9` И ошибка > 50%.
⚠ Читать ⑦a и ⑦c ВМЕСТЕ: если притязание плоско, а единиц в нём половина — плоскость есть
следствие умолчания, и менять формулу уверенности рано.

## ⑧ ЧЕЙ ПРОФИЛЬ ПОЛА ВЕРЕН — ПРЕ-РЕГИСТРАЦИЯ 08-18, ДО ПРОГОНА

Носителей «пола» в проде четыре, и два из них стоят в ОДНОЙ функции: смесь взвешивает плоскость по
ОБЪЯВЛЕННОМУ профилю (`d_pl = B·dy/h`, горизонт из закона источника), а `figure` тремя строками ниже
берёт тот же профиль С ПОПРАВКОЙ МАСШТАБА, измеренной по кадру. Поправка не мала: медиана 0.812,
в 67% кадров отличается от единицы больше чем на 10%.
⚠ Сама поправка НЕ доказывает, что объявленный профиль кривой: она меряет ход КАНАЛА, то есть
говорит лишь «эти двое расходятся». Кто прав — решает истина мира, и здесь она есть.

На клетках, которые сцена сама зовёт полом (`figure < 0.05`), сравниваются три ответа:
    (a) ОБЪЯВЛЕННЫЙ профиль      — чистая геометрия закона источника
    (b) он же × поправка кадра    — тот носитель, что живёт внутри `figure`
    (c) сшитый ответ канала       — то, что орган отдаёт наружу сегодня
  ⑧ ожидание: если (b) заметно лучше (a), плоскость входит в смесь кривым свидетелем и её σ обязана
    это знать; если (a) не хуже — поправка есть свойство КАНАЛА, и трогать плоскость нельзя.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scene_truth_probe.py
     ST_FRAMES (60) · ST_SEED (0) · ST_DRIVE (0 = ведёт харнесс, 1 = ведёт субстрат) · ST_THR (0.3)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.scene import Scene, Z_MAX, Z_MIN  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()
FRAMES = int(os.environ.get("ST_FRAMES", 60))
SEED = int(os.environ.get("ST_SEED", 0))
#: кто ведёт: 0 — опорный водитель ПРОБЫ (один маршрут в обеих ветках), 1 — сам субстрат
SELF_DRIVE = os.environ.get("ST_DRIVE", "0") == "1"

#: развёртка по размаху боковой стойки, МЕТРЫ — ручка прибора (см. цикл ниже)
SWAY_M = float(os.environ["ST_SWAY_M"]) if os.environ.get("ST_SWAY_M") else None
THR = float(os.environ.get("ST_THR", 0.3))


def _band(err, tru, lo, hi):
    m = (tru >= lo) & (tru < hi)
    return (float(np.median(err[m])) if m.sum() > 30 else float("nan"), int(m.sum()))


def main():
    """⚠⚠ СУДЬЯ ГОНЯЕТ ЖИВОЙ ТРАКТ, А НЕ СВОЮ КОПИЮ СЦЕНЫ. Первая редакция строила `Scene` рядом и
    кормила её собственной выборкой — то есть судила ПУТЬ, КОТОРОГО В ПРОДАКШЕНЕ НЕТ. Сцена в тракте
    принимает углы сетчатки и уже выбранные карты (`feed_sampled`), и мерить надо ровно её."""
    import inspect as _insp
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    from process.carla_host import _DEPTH_SCALE as _SC
    rt = Runtime(auto_load=False)
    # ⊗⊗⊗⊗ РАЗВЁРТКА ПРАВИТ САМ АКТ, А НЕ МИР. Первая редакция подменяла команду В МИРЕ
    # (`w.sway(B)`), оставив субстрату его собственный размах: мир двигал голову на 0.20 м, а орган
    # считал базу 0.003 м — и «чем больше база, тем хуже» было артефактом ПРИБОРА, а не свойством
    # органа (на синтетике он даёт 20.4 м против истинных 20.0 при том же B). ⇒ подменять надо
    # ВЕЛИЧИНУ, КОТОРУЮ ЗНАЮТ ОБА, иначе судья кормит подсудимого ложью о его же акте.
    if SWAY_M is not None:
        import process.eye_field as _EF
        _EF.sway_amplitude = lambda v_ms, f_px, _B=SWAY_M: (_B if float(v_ms) > 0.5 else 0.0)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    w = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=0.4)
    st = th = 0.0
    E, T, P, A, L = [], [], [], [], []
    G = []                     # (кадр, ошибка НА ВСЮ СЕТКУ, истина) — парное сравнение
    C = []                     # ⑦ (ошибка, conf, σ) поклеточно — притязание против правды
    F8: dict = {}              # ⑧ профили пола против истины
    for i in range(FRAMES):
        w.step(0.06, steer=st, throttle=th)
        fr = w.render()
        crashed, cspeed, kinds = w.take_hits()
        thin = (i % 3 != 0)
        kw = dict(semantic=w.semantic, nav=float(w.nav_hint()),
                  depth_law=w.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                  offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
        if not thin:
            kw["frame_right"] = w.render_right()
        tr = rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
        # ⊙⊙ АКТ ГОЛОВЫ ИСПОЛНЯЕТСЯ И ЗДЕСЬ. Судья ведёт мир сам (это его право — обе ветки идут
        # одним маршрутом), но АКТЫ субстрата обязан исполнять, иначе он судит орган, лишённый его
        # собственного условия: боковая стойка ЕСТЬ база триангуляции, и без неё третье
        # свидетельство не входит вовсе. ⚠ Признак этой болезни уже поймали числом: правка тракта
        # дала числа, идентичные до третьего знака, — «правка не в тракте», потому что база нулевая.
        # ⊙ Руль и газ судья по-прежнему держит СВОИ: акт головы не влияет на маршрут.
        # ⊙⊙ РАЗВЁРТКА ПО РАЗМАХУ (`ST_SWAY_M`) — ручка ПРИБОРА, а не органа: размах стойки есть
        # КОМПРОМИСС (длинная база точнее вдали, но у фазы конечный диапазон однозначности, и вблизи
        # она заворачивается), а выбирать компромисс надо ЗАМЕРОМ. Без переменной идёт то, что
        # вывело тело.
        _m0 = tr.get("motor") or {}
        w.sway(float(_m0.get("sway", 0.0)))
        # ⊙ И СВЕДЕНИЕ — тем же правом и по той же причине: акт субстрата обязан быть ИСПОЛНЕН,
        #   иначе судья мерит орган, лишённый его собственного условия. Копия честна ровно потому,
        #   что мир действительно повернул правый глаз.
        if SELF_DRIVE:
            m = tr.get("motor") or {}
            st, th = float(m.get("steer", 0.0)), float(m.get("throttle", 0.0))
        else:
            # ⊙ ОПОРНЫЙ ВОДИТЕЛЬ ПРОБЫ — чтобы обе ветки прошли ОДИН маршрут. Обе величины мир
            # нормировал сам: `car_x` в полуширинах дороги, `nav_hint` в долях прямого угла ⇒
            # ни одного подобранного коэффициента. Знак: мир рулит ВЛЕВО на плюсе, значит смещение
            # вправо (`car_x > 0`) компенсируется положительным рулём — проверено алгеброй 08-16.
            st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0))
            th = THR
        vs = getattr(rt, "_video_stream", None)
        sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None or i < 8:
            continue
        law = dict(w.depth_law())
        law.setdefault("fov_deg", 60.0)
        import process.video as _V
        tru_frame = Z_MAX * (1.0 - np.clip(np.asarray(w.depth, float), 0.0, _SC) / _SC)
        tru = _V._sample_angles(tru_frame, law, sc.th_y, sc.th_x)
        ok = np.isfinite(sc.z) & np.isfinite(tru) & (tru < 0.95 * Z_MAX) & (tru > Z_MIN)
        if ok.sum() < 20:
            continue
        E.append(np.abs(sc.z[ok] - tru[ok]) / np.maximum(tru[ok], 1e-6))
        T.append(tru[ok])
        # ⭐⭐⭐⭐⭐ ПОЛНАЯ СЕТКА, А НЕ ТОЛЬКО ОТВЕЧЕННОЕ — ИНАЧЕ ДВА ПРОГОНА НЕСОПОСТАВИМЫ.
        # ⊗⊗⊗⊗ Медиана считается по клеткам, где орган ОТВЕТИЛ, и правка, меняющая ОХВАТ, двигает
        # её ОТБОРОМ, а не точностью. Мерено на себе 08-22: акт сведения заглушил 15% направлений
        # в КАЖДОЙ полосе, и разница медиан была объявлена улучшением — ровно «вердикт по
        # несопоставимым популяциям» из чек-листа дома.
        # ⇒ судья держит карту ошибки НА ВСЮ СЕТКУ (`nan` = не ответил) и номер кадра, чтобы два
        #   прогона пересекались ПО КЛЕТКАМ и вопрос задавался на ОДНОЙ популяции.
        _eg = np.full(np.shape(sc.z), np.nan); _eg[ok] = E[-1]
        # ⚠ ЗНАМЕНАТЕЛЬ ОХВАТА — ТАМ, ГДЕ ЕСТЬ ИСТИНА, а не там, где ответил орган: собери его
        #   из той же маски, и охват выйдет 100% по построению (поймано на себе через минуту
        #   после того, как строка была написана).
        _tv = np.isfinite(tru) & (tru < 0.95 * Z_MAX) & (tru > Z_MIN)
        _tg = np.where(_tv, tru, np.nan)
        G.append((int(i), _eg.astype(np.float32), _tg.astype(np.float32)))
        # ⭐⭐⭐⭐ РАЗБИВКА ПО СЛОЮ — БЕЗ НЕЁ ВОПРОС ПРО ХОД НЕ СУДИТСЯ ВОВСЕ. Медиана по кадру есть
        # медиана ПОЛА (он занимает почти все направления), а третье свидетельство дальности живёт
        # на ТОРЧАЩЕМ: там пара слепнет по своей базе, а плоскость ложна по построению. Мерено
        # 08-18 (`range_world_gate` ⑩): на торчащем 8-30 высот ход вдвое точнее канала.
        # ⊙ «Торчит» спрашивается у самой сцены (`figure`), а не у истины: судить надо величиной,
        # которую орган знает о себе, иначе срез сам изготовит себе ответ.
        _fg = getattr(sc, "figure", None)
        if _fg is not None and np.shape(_fg) == np.shape(sc.z):
            _f = np.nan_to_num(_fg, nan=0.0)[ok]
            L.append((np.abs(sc.z[ok] - tru[ok]) / np.maximum(tru[ok], 1e-6), _f, tru[ok]))
        P.append(float(np.mean(sc.conf[ok])))
        # ⑦ притязание рядом с ошибкой — по КЛЕТКАМ, а не сводкой по кадру
        _e_ok = np.abs(sc.z[ok] - tru[ok]) / np.maximum(tru[ok], 1e-6)
        _nz = getattr(sc, "_noise", None)
        _nz_ok = (np.asarray(_nz, float)[ok] if _nz is not None and np.shape(_nz) == np.shape(sc.z)
                  else np.full(_e_ok.shape, np.nan))
        _fg2 = getattr(sc, "figure", None)
        _f_ok = (np.nan_to_num(np.asarray(_fg2, float), nan=0.0)[ok]
                 if _fg2 is not None and np.shape(_fg2) == np.shape(sc.z)
                 else np.full(_e_ok.shape, np.nan))
        C.append((_e_ok, np.asarray(sc.conf, float)[ok], _nz_ok, _f_ok, tru[ok]))
        # ⑧ два профиля пола против истины — на тех клетках, которые сцена сама зовёт полом
        import process.figure_ground as _FG
        from process.retina_ops import _floor_q_angles as _fba
        _fl_near = np.asarray(_fba(sc.th_y), float).reshape(-1, 1)
        _fl_near = np.broadcast_to(_fl_near, np.shape(sc.z))
        _sc_k = 1.0   # ⊙ покадровая поправка снесена 08-20: она пришла к 1.000 сама
        for _tag, _near in (("a", _fl_near), ("b", _fl_near * _sc_k)):
            _zp = np.clip(Z_MAX * (1.0 - np.clip(_near, 0.0, 16.0) / 16.0), Z_MIN, Z_MAX)
            F8.setdefault(_tag, []).append(
                np.abs(_zp[ok] - tru[ok]) / np.maximum(tru[ok], 1e-6))
        F8.setdefault("fig", []).append(_f_ok)
        F8.setdefault("c", []).append(_e_ok)
        # ⊙ ЧИТАЮТСЯ ВСЕ ВЕЛИЧИНЫ СЦЕНЫ, А НЕ ТОЛЬКО ДАЛЬНОСТЬ: публикация без читателя есть
        # обещание, которого никто не исполняет, и гейт провода считает её мёртвой по праву.
        A.append((float(getattr(sc, "_age", 0.0)),
                  float(np.mean(sc.edge)) if getattr(sc, "edge", None) is not None else np.nan,
                  float(np.nanmean(np.abs(sc.chroma))) if getattr(sc, "chroma", None) is not None
                  else np.nan,
                  np.nan))
    if not E:
        print("кадров не набралось — читать нечего")
        return
    err = np.concatenate(E)
    tru = np.concatenate(T)
    print(f"scene_truth · сид {SEED} · кадров {len(E)} · направлений {err.size} · "
          f"ведёт {'СУБСТРАТ' if SELF_DRIVE else f'ХАРНЕСС (газ {THR})'}")
    print(f"\n  ОТНОСИТЕЛЬНАЯ ОШИБКА ДАЛЬНОСТИ: медиана {np.median(err) * 100:.1f}% · "
          f"уверенность органа {np.mean(P):.2f}")
    # ⭐ ОХВАТ ПЕЧАТАЕТСЯ ВСЕГДА: медиана без него не читается, потому что правка может двигать её
    #   ОТБОРОМ, а не точностью.
    _cov = float(np.mean([np.isfinite(g[1]).sum() / max(np.isfinite(g[2]).sum(), 1) for g in G]))
    print(f"  ОХВАТ: орган ответил в {_cov * 100:.1f}% направлений, где истина есть")
    _dump = os.environ.get("ST_DUMP")
    if _dump:
        np.savez_compressed(_dump, idx=np.array([g[0] for g in G]),
                            err=np.stack([g[1] for g in G]), tru=np.stack([g[2] for g in G]))
        print(f"  ⊙ карта ошибки сохранена: {_dump}")
    _pair = os.environ.get("ST_PAIR")
    if _pair:
        _z = np.load(_pair)
        _oi = {int(v): k for k, v in enumerate(_z["idx"])}
        _a, _b, _nf = [], [], 0
        for _fi, _eg, _tg in G:
            if _fi not in _oi or np.shape(_z["err"][_oi[_fi]]) != np.shape(_eg):
                continue
            _oe = _z["err"][_oi[_fi]]
            _m = np.isfinite(_eg) & np.isfinite(_oe)      # ⊙ ОБЩАЯ популяция: ответили ОБА
            _a.append(_eg[_m]); _b.append(_oe[_m]); _nf += 1
        if _a:
            _a = np.concatenate(_a); _b = np.concatenate(_b)
            print("")
            print(f"  ⭐ ПАРНОЕ СРАВНЕНИЕ НА ОДНОЙ ПОПУЛЯЦИИ · общих кадров {_nf} · "
                  f"направлений {_a.size}")
            print(f"    ЭТОТ прогон  медиана {np.median(_a) * 100:5.1f}%")
            print(f"    ПРЕЖНИЙ      медиана {np.median(_b) * 100:5.1f}%")
            print(f"    ⊙ разница {(np.median(_a) - np.median(_b)) * 100:+5.2f} пункта · "
                  f"клеток, где ЭТОТ точнее: {float(np.mean(_a < _b)) * 100:.1f}%")
        else:
            print("")
            print("  ⚠ ПАРНОГО СРАВНЕНИЯ НЕТ: ни одного общего кадра либо форма сетки разная")
    print("\n  ПО ДАЛЬНОСТИ — у пары ошибка обязана РАСТИ, у хода падать:")
    for lo, hi in ((Z_MIN, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 0.95 * Z_MAX)):
        v, n = _band(err, tru, lo, hi)
        print(f"    {lo:5.1f}…{hi:5.1f} высот: {'—' if v != v else f'{v * 100:5.1f}%'} "
              f"({n} направлений)")
    if L:
        _e = np.concatenate([x[0] for x in L])
        _f = np.concatenate([x[1] for x in L])
        _t = np.concatenate([x[2] for x in L])
        print("\n  ПО СЛОЮ — там и живёт третье свидетельство (ход точен на ТОРЧАЩЕМ):")
        for nm, sel in (("пол   (figure<0.05)", _f < 0.05), ("торчит (figure>0.25)", _f > 0.25)):
            if sel.sum() < 100:
                print(f"    {nm}: — не набралось")
                continue
            print(f"    {nm}: {np.median(_e[sel]) * 100:5.1f}%  ({int(sel.sum())} направлений)")
            for lo, hi in ((2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 38.0)):
                _b = sel & (_t >= lo) & (_t < hi)
                if _b.sum() > 100:
                    print(f"        {lo:4.0f}…{hi:4.0f} высот: {np.median(_e[_b]) * 100:5.1f}%"
                          f"  ({int(_b.sum())})")
    if C:
        _ce = np.concatenate([c[0] for c in C])
        _cc = np.concatenate([c[1] for c in C])
        _cs = np.concatenate([c[2] for c in C])
        _cf2 = np.concatenate([c[3] for c in C])
        _tr_all = np.concatenate([c[4] for c in C])
        print()
        print("  ⑦ ЧЕСТНОСТЬ ПРИТЯЗАНИЯ (пре-регистрация: ошибка ПАДАЕТ с conf и РАСТЁТ с σ)")
        for nm, v, rising in (("conf", _cc, False), ("σ канала", _cs, True)):
            good = np.isfinite(v) & np.isfinite(_ce)
            if good.sum() < 100 or np.nanstd(v[good]) < 1e-12:
                print(f"    {nm:9s} ⊘ читать нельзя: {'нет значений' if good.sum() < 100 else 'величина ПОСТОЯННА'}")
                continue
            qs = np.quantile(v[good], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            row = []
            for lo, hi in zip(qs[:-1], qs[1:]):
                b = good & (v >= lo) & (v <= hi if hi == qs[-1] else v < hi)
                row.append(np.median(_ce[b]) * 100 if b.sum() > 50 else np.nan)
            print(f"    {nm:9s} по пятинам: " + " · ".join(f"{r:5.1f}%" for r in row))
            _r = np.asarray(row, float)
            _d = np.diff(_r) if rising else -np.diff(_r)
            _mono = bool(np.all(_d[np.isfinite(_d)] > 0))
            _best = int(np.nanargmin(_r))
            _worst = int(np.nanargmax(_r))
            print(f"              {'СЛЕДИТ (монотонно)' if _mono else '**НЕ СЛЕДИТ**: немонотонно'}"
                  f" — лучшая пятина {_best + 1}, худшая {_worst + 1}"
                  f" ({_r[_best]:.1f}% против {_r[_worst]:.1f}%)")
        if np.isfinite(_cf2).any():
            _hi_q = np.nanquantile(_cc, 0.8)
            _top = _cc >= _hi_q
            for _nm, _sel in (("вся верхняя пятина conf", _top),
                              ("  из неё ПОЛ  (figure<0.05)", _top & (_cf2 < 0.05)),
                              ("  из неё ТОРЧИТ (figure>0.25)", _top & (_cf2 > 0.25))):
                if _sel.sum() > 50:
                    print(f"    ⑦e {_nm:<30} ошибка {np.median(_ce[_sel]) * 100:5.1f}%"
                          f" · клеток {int(_sel.sum())} ({100 * _sel.mean():4.1f}%)")
        # ⑦f ДВА ПРИТЯЗАНИЯ ДРУГ ПРОТИВ ДРУГА. Если `conf` высока ТАМ ЖЕ, где велика собственная
        # σ, то орган одновременно говорит «верь мне» и «я не знаю» — и потребитель читает первое.
        # Случайно такое совпадение дало бы 20% верхней пятины conf внутри верхней пятины σ.
        _gs = np.isfinite(_cs) & np.isfinite(_cc)
        if _gs.sum() > 1000:
            _q_c = np.nanquantile(_cc[_gs], 0.8)
            _q_s = np.nanquantile(_cs[_gs], 0.8)
            _topc = _gs & (_cc >= _q_c)
            _both = _topc & (_cs >= _q_s)
            print(f"    ⑦f верхняя пятина conf, попавшая в верхнюю пятину σ: "
                  f"{100 * _both.sum() / max(_topc.sum(), 1):4.1f}% (случайно было бы 20%)"
                  f" · ошибка там {np.median(_ce[_both]) * 100:5.1f}%")
            _dal = _tr_all[_both] if _tr_all is not None and _tr_all.shape == _ce.shape else None
            if _dal is not None and _dal.size:
                print(f"       и лежат они на дальности: медиана {np.median(_dal):5.1f} высот")
        _one = float(np.mean(_cc >= 0.999999))
        _liar = float(np.mean((_cc >= 0.9) & (_ce > 0.5)))
        print(f"    ⑦c conf РОВНО 1.0 (подпись УМОЛЧАНИЯ): {100 * _one:.1f}% клеток")
        print(f"    ⑦d уверенная ложь (conf ≥ 0.9 и ошибка > 50%): {100 * _liar:.1f}% клеток")
    if F8.get("a") and F8.get("fig"):
        _fa = np.concatenate(F8["a"]); _fb = np.concatenate(F8["b"])
        _fc = np.concatenate(F8["c"]); _ff = np.concatenate(F8["fig"])
        _flo = np.isfinite(_ff) & (_ff < 0.05)
        print()
        print("  ⑧ ЧЕЙ ПРОФИЛЬ ПОЛА ВЕРЕН (только клетки, которые сцена зовёт полом)")
        if _flo.sum() > 500:
            print(f"    (a) ОБЪЯВЛЕННЫЙ профиль        {np.median(_fa[_flo]) * 100:5.1f}%")
            print(f"    (b) он же × поправка кадра     {np.median(_fb[_flo]) * 100:5.1f}%")
            print(f"    (c) сшитый ответ канала        {np.median(_fc[_flo]) * 100:5.1f}%"
                  f"   · клеток {int(_flo.sum())}")
        else:
            print("    ⊘ клеток пола не набралось")
    if A:
        _a = np.asarray(A, float)
        print(f"\n  ВЕЛИЧИНЫ СЦЕНЫ: возраст {np.nanmean(_a[:, 0]):.3f} · "
              f"грань {np.nanmean(_a[:, 1]):.4f} · |цвет| {np.nanmean(_a[:, 2]):.4f} · "
              )
    print("\n  ⊙ Судья ЗРЕНИЯ: секунды на прогон против десятков минут у эталона езды,")
    print("    и он судит ОРГАН, а не всю цепь до колёс.")


if __name__ == "__main__":
    main()
