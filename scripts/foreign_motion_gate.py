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
    return 0


if __name__ == "__main__":
    sys.exit(main())
