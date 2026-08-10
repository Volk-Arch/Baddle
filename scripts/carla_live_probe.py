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
     получило ЗАРАБОТАННУЮ глубину (`_depth_conf is not None`). НОЛЬ у любого — шаг не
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

    run = FreeRun(rt, eyes=True, duration_s=SECONDS,
                  world_kw={"engine": "carla10", "carla_port": PORT, "city": True})
    rows = []
    t0 = time.time()
    run.start()
    try:
        while time.time() - t0 < SECONDS:
            time.sleep(0.5)
            vs = getattr(rt, "_video_stream", None)
            if vs is None:
                continue
            seen["ticks"] += 1
            if getattr(vs, "_depth_conf", None) is not None:
                seen["earned_depth"] += 1
            fld = getattr(vs, "_last_field", None)
            rows.append((
                float((getattr(fld, "_limits", {}) or {}).get("d_vis", np.nan)) if fld else np.nan,
                float(getattr(rt, "_place_agree", np.nan) or np.nan),
                float(getattr(vs, "_last_speed", 1.0) or 1.0),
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
    print("\n⊙ Это ПЕРВЫЙ вопрос из трёх. Профиль уверенности по эксцентриситету снимается только\n"
          "  после того, как ① ответил утвердительно: мерить деградацию у органа, который не\n"
          "  зовётся, значит мерить собственный шум.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
