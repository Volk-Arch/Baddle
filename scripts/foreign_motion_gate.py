"""ЧУЖОЕ ДВИЖЕНИЕ: НАХОДИТ ЛИ ОРГАН МАШИНЫ ТАМ, ГДЕ ОНИ ЕСТЬ.

⊙⊙ ВОПРОС ОРГАНА, СКАЗАННЫЙ ПО-ЧЕЛОВЕЧЕСКИ: «что здесь движется САМО, а не потому, что еду я».
Ответ на него нужен полю: по клетке, которая живёт своей жизнью, планировать нельзя.

⊗⊗⊗⊗ ПОЧЕМУ ПОНАДОБИЛСЯ НОВЫЙ СУДЬЯ. Первый заход мерил ДОЛЮ КЛЕТОК остатка по всему кадру на
пустой дороге против дороги с трафиком — и дал 5.30% против 4.97%, то есть «орган не различает».
Проверка ПРИБОРА отменила этот вывод: машины в мире есть (73 штуки при `traffic=0.4`), но ближайшие
стоят в 45-54 м — это 30+ высот глаза, их угловой размер мал, и сигнал тонет в доле по всему кадру.
⇒ **Судья, который смотрит НЕ ТУДА, где живёт явление, отвечает шумом.** Здесь он смотрит в клетки,
куда машины ПРОЕЦИРУЮТСЯ, и сравнивает их с фоном того же кадра.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ① ПОПАДАНИЕ: доля остатка В ОКНАХ МАШИН обязана быть ВЫШЕ, чем на фоне того же кадра. Не выше —
    орган не отвечает на свой вопрос, какой бы стройной ни была его физика.
  ② ЛОЖНАЯ ТРЕВОГА: на пустой дороге (`traffic=0`) весь остаток есть ложь по построению — мир
    статичен кроме меня. Печатается как есть.
  ③ САМОПРОВЕРКА ПРИБОРА: печатается, сколько машин попало в кадр. Ноль машин в кадре ⇒ ① не
    читать вовсе (ровно та ошибка, что отменила первый заход).
  ④ ТОТ ЖЕ ВОПРОС, ЗАДАННЫЙ ПРО ВЕЩЬ (пре-регистрация 08-18, ДО прогона). Объектный этаж с
    08-18 не считает подвижность сам, а читает ответ этого органа по маске предмета. Значит и
    судить его надо здесь же: род движения у предметов, чей адрес попал в ОКНО МАШИНЫ, обязан
    быть ВЫШЕ, чем у остальных предметов того же кадра. Не выше — этаж получил провод, но не
    ответ, и это ровно тот дефект, ради которого две самоделки были снесены.
    ⚠ ЧЕСТНАЯ ГРАНИЦА, И ПОЭТОМУ ЧТЕНИЙ ДВА. Строгое — АДРЕС вещи (центр маски) внутри окна:
    большая область своим центром туда не попадёт, даже если накрывает машину краем. Мягкое —
    ОХВАТ (bbox вещи накрывает центр окна): его верхняя граница завышена по построению, потому
    что область во весь кадр накрывает всё. Расходятся они не случайно: строгое отвечает «этаж
    ВИДИТ машину как вещь», мягкое — «машина хотя бы попала внутрь чего-то найденного».
    ⊗ Мерено 08-18: строгое дало 0 из 96 при 13 машинах в кадре — то есть объектный этаж НЕ
    СТАВИТ вещь там, где машина, и это про этаж, а не про подвижность.

⚠ ЧЕСТНАЯ ГРАНИЦА: проекция берётся ГЕОМЕТРИЕЙ (позиция машины относительно меня ⊕ мой курс), то
есть предполагается, что машина видна и не закрыта. Окно грубое — квадрат вокруг центра проекции.
Прибор отвечает «попадает ли остаток В ОБЛАСТЬ машины», а не «обводит ли он её точно».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/foreign_motion_gate.py
     FM_FRAMES (40) · FM_SEED (0) · FM_TRAFFIC (0.4)
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("FM_FRAMES", 40))
SEED = int(os.environ.get("FM_SEED", 0))
TRAFFIC = float(os.environ.get("FM_TRAFFIC", 0.4))


def _windows(world, shape, law):
    """Куда проецируются чужие машины — грубые окна в координатах СЕТЧАТКИ.

    ⊙ Ни одного подобранного числа: столбец берётся углом на машину от моего курса, строка — той же
    плоскостью пола, которой живёт весь дом (`z = f·h/(y − y₀)` ⇒ `y = y₀ + f·h/z`), размер окна —
    угловым размером машины на её дальности (ширина корпуса объявлена телом)."""
    from process.eye_field import BODY_HALF_M
    h, w = shape
    fov = float(law.get("fov_deg", 90.0))
    f = 0.5 * w / max(math.tan(math.radians(fov) * 0.5), 1e-9)
    y0 = float(law.get("horizon_frac", 0.5)) * h
    eye_h = float(law.get("eye_h", 1.5)) or 1.5
    me = np.asarray(world.env.agent.position, float)[:2]
    psi = float(world.heading)
    fwd = np.array([math.cos(psi), math.sin(psi)])
    rgt = np.array([math.sin(psi), -math.cos(psi)])
    out = []
    veh = getattr(getattr(world.env.engine, "traffic_manager", None), "vehicles", None) or []
    for v in veh:
        d = np.asarray(v.position, float)[:2] - me
        z, x = float(d @ fwd), float(d @ rgt)
        if z < 3.0:                                   # позади или вплотную — не судится
            continue
        col = 0.5 * w + f * x / z
        row = y0 + f * eye_h / z
        if not (0 <= col < w and 0 <= row < h):
            continue
        half = max(2.0, f * BODY_HALF_M / z)          # угловой размер корпуса на этой дальности
        out.append((int(row), int(col), int(half)))
    return out, f


def main():
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=TRAFFIC)
    hit, bg, seen_veh, frames = [], [], 0, 0
    obj_hit, obj_bg = [], []                      # ④ род движения у предметов: в окне машины / вне
    cov_hit, cov_bg = [], []                      # ④ то же по ОХВАТУ: bbox вещи накрывает машину
    try:
        for i in range(FRAMES):
            w.step(0.06, steer=float(np.clip(-1.2 * w.car_x, -1.0, 1.0)), throttle=0.35)
            tr = rt.feed_video_frame(w.render(), frame_right=w.render_right(), depth=None,
                                     semantic=w.semantic, nav=w.nav_hint(),
                                     depth_law=w.depth_law(), g_lat=w.g_lat, g_lon=w.g_lon,
                                     dt=0.06)
            w.sway(float((tr.get("motor") or {}).get("sway", 0.0)))
            if i < 8:
                continue
            fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
            ch = getattr(fld, "_churn", None) if fld is not None else None
            if ch is None:
                continue
            ch = np.asarray(ch, bool)
            wins, _f = _windows(w, ch.shape, w.depth_law())
            frames += 1
            if not wins:
                continue
            mask = np.zeros_like(ch)
            for r, c, hf in wins:
                mask[max(0, r - hf):r + hf + 1, max(0, c - hf):c + hf + 1] = True
            if mask.sum() < 4:
                continue
            seen_veh += len(wins)
            hit.append(float(ch[mask].mean()))
            bg.append(float(ch[~mask].mean()))
            # ④ тот же вопрос про ВЕЩЬ: окна берутся в ПИКСЕЛЯХ (там линейная проекция точна),
            # адрес вещи — центр её маски, род движения — то, что этаж о ней помнит
            _fp = getattr(getattr(rt, "_video_stream", None), "_foreign_px", None)
            if _fp is None:
                continue
            _pw, _ = _windows(w, np.shape(_fp), w.depth_law())
            _pm = np.zeros(np.shape(_fp), bool)
            for r, c, hf in _pw:
                _pm[max(0, r - hf):r + hf + 1, max(0, c - hf):c + hf + 1] = True
            _mvd = getattr(rt, "_object_moving", None) or {}
            _pos = getattr(rt, "_object_pos", None) or {}
            for _s in (getattr(rt, "_object_last_seen", None) or []):
                _p, _mv = _pos.get(_s["id"]), _mvd.get(_s["id"])
                if _p is None or _mv is None:
                    continue
                _r = min(int(float(_p["cy"]) * _pm.shape[0]), _pm.shape[0] - 1)
                _c = min(int(float(_p["cx"]) * _pm.shape[1]), _pm.shape[1] - 1)
                (obj_hit if bool(_pm[_r, _c]) else obj_bg).append(float(_mv))
                _bb = _p.get("bbox")
                _cov = bool(_bb) and any(_bb[0] <= c <= _bb[2] and _bb[1] <= r <= _bb[3]
                                         for r, c, _hf in _pw)
                (cov_hit if _cov else cov_bg).append(float(_mv))
    finally:
        try:
            w.close()
        except Exception:
            pass

    print("=" * 88)
    print(f"ЧУЖОЕ ДВИЖЕНИЕ · сид {SEED} · трафик {TRAFFIC} · кадров с полем {frames}")
    print(f"  ③ САМОПРОВЕРКА: машин попало в кадр {seen_veh} (в среднем "
          f"{seen_veh / max(len(hit), 1):.1f} на кадр, окон-кадров {len(hit)})")
    if not hit:
        print("  ⚠⚠ НИ ОДНОЙ МАШИНЫ В КАДРЕ — ① читать нельзя, судья не различает условий")
        return 1
    mh, mb = float(np.median(hit)), float(np.median(bg))
    print(f"  ① В ОКНАХ МАШИН: {100 * mh:5.2f}% клеток остатка")
    print(f"    на ФОНЕ того же кадра: {100 * mb:5.2f}%")
    print(f"    ⇒ отношение {mh / max(mb, 1e-9):.2f}x — "
          f"{'НАХОДИТ' if mh > 1.3 * mb else '**НЕ НАХОДИТ**: остаток не связан с чужим движением'}")
    print(f"  ④ ТОТ ЖЕ ВОПРОС ПРО ВЕЩЬ: предметов в окнах машин {len(obj_hit)} · прочих {len(obj_bg)}")
    if obj_hit and obj_bg:
        _oh, _ob = float(np.mean(obj_hit)), float(np.mean(obj_bg))
        print(f"    род движения: в окне {_oh:.3f} · вне {_ob:.3f}"
              f"    ⇒ {'РАЗЛИЧАЕТ' if _oh > _ob else '**НЕ РАЗЛИЧАЕТ**'}")
    else:
        print("    ⊘ строгое чтение невозможно: одна из корзин пуста — этаж не ставит вещь в окно машины")
    print(f"    …по ОХВАТУ (bbox накрывает машину): {len(cov_hit)} · прочих {len(cov_bg)}")
    if cov_hit and cov_bg:
        _ch, _cb = float(np.mean(cov_hit)), float(np.mean(cov_bg))
        print(f"    род движения: накрывает {_ch:.3f} · нет {_cb:.3f}"
              f"    ⇒ {'РАЗЛИЧАЕТ' if _ch > _cb else '**НЕ РАЗЛИЧАЕТ**'}")
    else:
        print("    ⊘ и мягкое чтение невозможно: одна из корзин пуста")
    return 0


if __name__ == "__main__":
    sys.exit(main())
