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
    for i in range(FRAMES):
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
        # ⊙ ЧИТАЮТСЯ ВСЕ ВЕЛИЧИНЫ СЦЕНЫ, А НЕ ТОЛЬКО ДАЛЬНОСТЬ: публикация без читателя есть
        # обещание, которого никто не исполняет, и гейт провода считает её мёртвой по праву.
        A.append((float(getattr(sc, "_age", 0.0)),
                  float(np.mean(sc.edge)) if getattr(sc, "edge", None) is not None else np.nan,
                  float(np.nanmean(np.abs(sc.chroma))) if getattr(sc, "chroma", None) is not None
                  else np.nan,
                  float(np.isfinite(sc.tau).mean()) if getattr(sc, "tau", None) is not None
                  else np.nan))
    if not E:
        print("кадров не набралось — читать нечего")
        return
    err = np.concatenate(E)
    tru = np.concatenate(T)
    print(f"scene_truth · сид {SEED} · кадров {len(E)} · направлений {err.size} · "
          f"ведёт {'СУБСТРАТ' if SELF_DRIVE else f'ХАРНЕСС (газ {THR})'}")
    print(f"\n  ОТНОСИТЕЛЬНАЯ ОШИБКА ДАЛЬНОСТИ: медиана {np.median(err) * 100:.1f}% · "
          f"уверенность органа {np.mean(P):.2f}")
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
    if A:
        _a = np.asarray(A, float)
        print(f"\n  ВЕЛИЧИНЫ СЦЕНЫ: возраст {np.nanmean(_a[:, 0]):.3f} · "
              f"грань {np.nanmean(_a[:, 1]):.4f} · |цвет| {np.nanmean(_a[:, 2]):.4f} · "
              f"tau конечна {np.nanmean(_a[:, 3]):.2f}")
    print("\n  ⊙ Судья ЗРЕНИЯ: секунды на прогон против десятков минут у эталона езды,")
    print("    и он судит ОРГАН, а не всю цепь до колёс.")


if __name__ == "__main__":
    main()
