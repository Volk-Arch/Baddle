"""ЖИВАЯ CARLA: разблокируются ли шаги 9 (место → потребитель) и 12 (глаз → уверенность поля).

⊙⊙⊙⊙ ПОВОД. Оба шага роадмапа помечены «⚠ только живая CARLA», и причина у каждого своя:
  · **12** — эксцентриситет судится ТОЛЬКО там, где глаз реально движется, а глубина ЗАРАБАТЫВАЕТСЯ.
    В мире проб глубина даётся на весь кадр, и деградация от увода взгляда вышла бы искусственной;
  · **9** — `_place_agree` (согласие двух кодов места) различается только на настоящей незнакомости,
    а «песочница не зовёт `see_place`/`see_object`, там мертвы и место, и его уверенность».

⚠⚠ И ИМЕННО ПОЭТОМУ ПЕРВЫЙ ВОПРОС ЗДЕСЬ — НЕ «КАКОЕ ЧИСЛО», А «ЗОВЁТСЯ ЛИ ОРГАН ВООБЩЕ».
Записано прямо: ездовые пробы для этих долгов не годились, потому что `city_throttle_probe` не звал
ни `see_place`, ни `see_object`, и прогоны «до/после» совпадали БИТ В БИТ. Живой мир этого сам по
себе не чинит — если тракт вождения не заходит в органы места и взгляда, CARLA ничего не
разблокирует. ⇒ считаем ВЫЗОВЫ, и только потом читаем величины.

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  ① **ЖИВОСТЬ**: сколько раз за прогон вызваны `see_place` и `see_object`, и сколько раз поле
     получило ЗАРАБОТАННУЮ глубину (`_depth_map is not None`). НОЛЬ у любого — шаг не
     разблокирован, и это ответ, а не неудача прогона;
  ② **шаг 12**: есть ли у уверенности глубины ЗАВИСИМОСТЬ ОТ ЭКСЦЕНТРИСИТЕТА — `conf` в кольцах
     вокруг точки взгляда. Ровный профиль ⇒ глазу нечем влиять на `trust`, и «увёл взгляд → поле
     сбросило темп» строить не на чем;
  ③ **шаг 9**: варьируется ли `_place_agree` и сопровождается ли его падение чем-нибудь в
     поведении. Константа ⇒ адресата назвать нечем (а назначать «из головы» роадмап запрещает).

⊙ Прогон КОРОТКИЙ и на заработанной глубине (`eyes=True`): вопрос про наличие сигнала, а не про
качество езды. ⚠ Авто-езда наводняет `phase_memory` — здесь субстрат рулит сам, как в эталоне.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/carla_live_probe.py
     CL_SECONDS — длительность (60) · CL_PORT — порт CARLA (2000)
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

SECONDS = float(os.environ.get("CL_SECONDS", 60))
PORT = int(os.environ.get("CL_PORT", 2000))


def main():
    from api.runtime import Runtime
    from process.drive_runner import FreeRun
    rt = Runtime(auto_load=False)

    # ── СЧЁТЧИКИ ЖИВОСТИ: оборачиваем органы, ничего в них не меняя ──────────────
    # ⊙ Прибор не спрашивает у кода, «должен ли» он звать орган: он считает ФАКТ вызова. Именно
    #   этого не хватало прежним ездовым пробам, и потому их «до/после» совпадали бит в бит.
    seen = {"see_place": 0, "see_object": 0, "earned_depth": 0, "ticks": 0}
    for nm in ("see_place", "see_object"):
        _orig = getattr(rt, nm, None)
        if _orig is None:
            continue

        def _wrap(*a, _o=_orig, _n=nm, **kw):
            seen[_n] += 1
            return _o(*a, **kw)
        try:
            setattr(rt, nm, _wrap)
        except Exception:
            pass

    # ⚠ `eyes` ДЛЯ CARLA ЧИТАЕТСЯ ИЗ `world_kw`, а не из одноимённого аргумента: у ветки carla10
    # `FreeRun` переопределяет его конфигом (`self.eyes = world_kw.get("eyes", False)`), чтобы
    # переход на заработанную глубину был РЕШЕНИЕМ, а не побочным эффектом. Первый заход передал
    # его мимо — и прогон честно показал `earned_depth = 0`, то есть даровую глубину, на которой
    # эксцентриситет мерить бессмысленно (она идеальна везде).
    run = FreeRun(rt, eyes=True, duration_s=SECONDS,
                  world_kw={"engine": "carla10", "carla_port": PORT, "city": True,
                            "eyes": True})
    rows = []
    ring_conf = [[], [], [], []]      # уверенность по кольцам эксцентриситета
    said = {}                         # что субстрат смог сказать НА ЖИВОМ тике
    t0 = time.time()
    run.start()
    try:
        while time.time() - t0 < SECONDS:
            time.sleep(0.5)
            vs = getattr(rt, "_video_stream", None)
            if vs is None:
                continue
            seen["ticks"] += 1
            if getattr(vs, "_depth_map", None) is not None:
                seen["earned_depth"] += 1
            # ⊙⊙ ШАГ 12 ПО СУЩЕСТВУ: профиль уверенности ПО КОЛЬЦАМ вокруг точки взгляда. Закон
            # эксцентриситета уже стоит в ОБЪЕДИНЕНИИ оценок (`_earned_disparity(gaze=…)`), но
            # вопрос не в том, применён ли он, а в том, ВИДЕН ЛИ ОН В `conf` — потому что дальше
            # именно `conf` решает, войдёт ли клетка в `trust`, а `trust` даёт `d_vis` и темп.
            # ⚠ Мерить это можно ТОЛЬКО на заработанной глубине: у даровой уверенность одинакова
            # везде по построению, и профиль вышел бы плоским не по делу.
            dc = getattr(vs, "_depth_map", None)
            if dc is not None and np.ndim(dc) == 2:
                gz = getattr(vs, "_gaze", None) or (0.5, 0.5)
                _h, _w = np.shape(dc)
                _yy, _xx = np.mgrid[0:_h, 0:_w]
                # эксцентриситет в ПОЛУОСЯХ кадра — та же мерка, что у закона зерна
                _e = np.hypot((_xx / max(_w - 1, 1) - float(gz[0])) / 0.5,
                              (_yy / max(_h - 1, 1) - float(gz[1])) / 0.5)
                for _b, (_lo, _hi) in enumerate(((0.0, 0.4), (0.4, 0.8), (0.8, 1.2), (1.2, 9.9))):
                    _m = (_e >= _lo) & (_e < _hi) & np.isfinite(dc)
                    if _m.any():
                        ring_conf[_b].append(float(np.mean(dc[_m])))
            # ⚠ РЕЧЬ СПРАШИВАЕТСЯ НА ЖИВОМ ТИКЕ, А НЕ ПОСЛЕ ОСТАНОВКИ: первый заход спросил после
            # `run.stop()` и получил `None` там, где контракт обещает список — поток уже разобран.
            # Это тот же класс, что «проба меряет не то, чем живёт продакшен», только по ВРЕМЕНИ.
            if seen["ticks"] % 8 == 1:
                # ⊗ «что вижу по граням» (`describe_scene`) снесено 08-27 с лицевым этажом вещи:
                #   грани читались из масок Ψ, а масок нет. Осталось «где я» и «что дальше».
                try:
                    # ⊗ ЗДЕСЬ СПРАШИВАЛОСЬ `_place_here`, КОТОРОГО НЕ СУЩЕСТВОВАЛО: его ставила
                    #   `_place_by_things_step`, не звавшаяся с 08-27 и снесённая 08-30. `getattr`
                    #   молча отдавал None, и «где я» не печаталось ни разу — проба выглядела живой.
                    #   Спрашиваем то, что тракт держит на самом деле: последний вид места.
                    _n = rt._place_name(getattr(rt, "_scene_last", None))
                    if _n:
                        said["где я"] = _n
                except Exception:
                    pass
            fld = getattr(vs, "_last_field", None)
            rows.append((
                float((getattr(fld, "_limits", {}) or {}).get("free_ahead", np.nan)) if fld else np.nan,
                float(getattr(rt, "_place_agree", np.nan) or np.nan),
                float(getattr(getattr(vs, "body", None), "pace", 0.0) or 0.0),
                float((getattr(vs, "_gaze", None) or (0.5, 0.5))[0]),
                float((getattr(vs, "_gaze", None) or (0.5, 0.5))[1])))
    finally:
        run.stop()

    a = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
    print(f"\nпрогон {SECONDS:.0f} с · снимков {len(a)}\n")
    print("① ЖИВОСТЬ ОРГАНОВ — зовутся ли они в живом заезде ВООБЩЕ")
    for k, v in seen.items():
        print(f"   {k:<14} {v}")
    ok_live = seen["see_place"] > 0
    print(f"   ⇒ шаг 9 {'РАЗБЛОКИРОВАН' if ok_live else 'НЕ разблокирован'}: "
          f"{'орган места зовётся' if ok_live else 'см. выше — тракт вождения в него не заходит'}")

    if len(a):
        pa = a[:, 1][np.isfinite(a[:, 1])]
        dv = a[:, 0][np.isfinite(a[:, 0])]
        print("\n③ МЕСТО — есть ли чему становиться потребителем")
        print(f"   `_place_agree`: снимков {len(pa)}"
              + (f" · медиана {np.median(pa):.3f} · разброс {np.std(pa):.3f}" if len(pa) else " — НЕТ"))
        print(f"   `d_vis`: снимков {len(dv)}"
              + (f" · медиана {np.median(dv):.2f} · разброс {np.std(dv):.2f}" if len(dv) else " — НЕТ"))
        if len(a[:, 3]):
            print(f"\n② ВЗГЛЯД — двигается ли он вообще: x {np.std(a[:, 3]):.4f} · "
                  f"y {np.std(a[:, 4]):.4f} (разброс по прогону)")
    if any(ring_conf):
        print("\n② ШАГ 12 — ПАДАЕТ ЛИ УВЕРЕННОСТЬ С ЭКСЦЕНТРИСИТЕТОМ (кольца вокруг взгляда)")
        _lbl = ("e<0.4 (фовеа)", "0.4-0.8", "0.8-1.2", "e>1.2 (край)")
        _med = []
        for _b, _nm in enumerate(_lbl):
            _v = ring_conf[_b]
            _m = float(np.median(_v)) if _v else float("nan")
            _med.append(_m)
            print(f"   {_nm:<16} conf {_m:9.5f}   снимков {len(_v)}")
        _fin = [x for x in _med if np.isfinite(x)]
        if len(_fin) >= 2 and abs(_fin[0]) > 1e-12:
            _drop = 1.0 - _fin[-1] / _fin[0]
            print(f"   ⇒ спад от фовеи к краю: {_drop:+.1%} — "
                  + ("СИГНАЛ ЕСТЬ, есть что вести в `trust`" if abs(_drop) > 0.10 else
                     "ПЛОСКО: глазу нечем влиять на `trust`, шаг 12 строить не на чем"))
    # ⊙⊙⊙⊙ И ГЛАВНЫЙ ВОПРОС ШАГА 12 — НЕ «ЕСТЬ ЛИ СИГНАЛ», А «НЕ ДОХОДИТ ЛИ ОН УЖЕ». `conf` входит
    # в ПРИТЯЗАНИЕ канала (`c·excess ≥ σ₀`), а клетка без притязания объявляется «не знаю» и НЕ
    # входит в `trust`; `trust` даёт `d_vis`, а тот — темп по закону Ли. То есть провод «глаз →
    # уверенность поля» может быть УЖЕ ПРОЛОЖЕН, и строить его заново значило бы завести второе
    # представление. ⇒ спрашиваем связь увода взгляда с видимой далью НА ТЕХ ЖЕ данных.
    if len(a) > 8:
        _ecc = np.hypot(a[:, 3] - 0.5, a[:, 4] - 0.5)
        _dv = a[:, 0]
        _m = np.isfinite(_ecc) & np.isfinite(_dv)
        if _m.sum() > 8 and _ecc[_m].std() > 1e-9 and _dv[_m].std() > 1e-9:
            _c = float(np.corrcoef(_ecc[_m], _dv[_m])[0, 1])
            print(f"\n④ ДОХОДИТ ЛИ ЭКСЦЕНТРИСИТЕТ ДО ВИДИМОЙ ДАЛИ: corr(увод взгляда, d_vis) "
                  f"{_c:+.3f} на {int(_m.sum())} снимках")
            print("   ⇒ " + ("ОТРИЦАТЕЛЬНАЯ связь: увёл взгляд — даль КОРОЧЕ, провод УЖЕ ЖИВ"
                             if _c < -0.2 else
                             "связи нет: сигнал в `conf` есть, но до `d_vis` не доезжает"))
    # ⊙⊙⊙⊙ ⑤ МОЖЕТ ЛИ ОН СКАЗАТЬ, ГДЕ ЕДЕТ И ЧТО ВИДИТ. Цель всей линии — не |car_x|, а субстрат,
    # который РУЛИТ САМ и при этом ГОВОРИТ. Речь построена (`_place_name` — где я, по тому что
    # стои́т · `what_is_ahead` — что дальше), но ни разу не спрошена В ЖИВОМ ЗАЕЗДЕ.
    # ⊗ Третьего вопроса — «что вижу по граням» — больше нет: он читал маски Ψ, снесён 08-27.
    vs = getattr(rt, "_video_stream", None)
    print("\n⑤ МОЖЕТ ЛИ ОН СКАЗАТЬ — тракт речи в живом заезде")
    _say = {}
    try:
        _say["что дальше (what_is_ahead)"] = rt.what_is_ahead()
    except Exception as e:
        _say["что дальше (what_is_ahead)"] = f"⊗ {type(e).__name__}"
    try:
        _say["где я (_place_name)"] = said.get("где я")
    except Exception as e:
        _say["где я (_place_name)"] = f"⊗ {type(e).__name__}"
    for _k, _v in _say.items():
        _txt = repr(_v)
        print(f"   {_k:<28} {_txt[:96]}")
    _quiet = [k for k, v in _say.items() if v in (None, [], {}, "")]
    print(f"   ⇒ молчит про: {', '.join(_quiet) if _quiet else '— ничего, говорит про всё'}")
    print("   ⊙ Молчание тут НЕ дефект тракта: `describe_scene` отдаёт только то, что резонирует с\n"
          "     ВЫУЧЕННЫМ, а в CARLA субстрату никто ничего не называл. Вопрос не «почему молчит»,\n"
          "     а «спрашивает ли он САМ» — активное обучение уже построено (`object_deixis`).")
    print("\n⊙ Порядок вопросов не украшение: мерить деградацию у органа, который не зовётся,\n"
          "  значит мерить собственный шум. ① отвечает утвердительно ⇒ ② читается.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
