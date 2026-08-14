"""НАСЕЛЁН ЛИ МИР — и наша ли вина, что он пуст.

⊗⊗⊗⊗ ПОВОД (08-07). В роадмапе девять открытых пунктов ждут одного и того же: «мир беден».
Записано как свойство MetaDrive — `blocked_share` **0.000 во ВСЕХ кадрах**, ударов за 2100
кадров **0**, «на трафике вся масочная половина физики». Из этого выросло предложение выбросить
MetaDrive целиком и оставить только CARLA.

⊙⊙ НО ЧИСЛО СНЯТО НЕ С СИМУЛЯТОРА, А С НАШЕЙ НАСТРОЙКИ. `MetaDriveWorld(traffic=0.05)` —
умолчание, и его не поднимает НИКТО, кроме одной пробы (`parallax_split_probe` ставит 0.4).
Песочницу обогатить было нельзя; эту — можно одним числом. Прежде чем менять мир, надо
проверить, крутили ли мы ручку.

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  ⓪ **САМОПРОВЕРКА ПРИБОРА.** При `traffic=0.0` чужих машин обязан быть НОЛЬ. Не будет — ручка
     не та, и все числа ниже читать нельзя (мерил бы не трафик, а что-то другое).
  ① **НАСЕЛЁННОСТЬ РАСТЁТ С РУЧКОЙ**: число чужих машин в мире монотонно по `traffic`.
     Не вырастет — вина на симуляторе, и тогда предложение «только CARLA» подтверждено.
  ② **СУБСТРАТ ИХ ВИДИТ**: доля кадров, где поле нашло хоть одну ЗАНЯТУЮ клетку (`state == 2`).
     Это и есть та «масочная половина физики», которая сейчас не работает НИ РАЗУ.
  ③ **ПОЛЕ НА НИХ ОТВЕЧАЕТ**: доля кадров, где `block != "none"`, и распределение причин.
     ⇒ ① растёт, а ② или ③ нет — тогда дефект НАШ, а не мира: населили и не увидели.

⚠ Здесь НЕ судится качество езды. Это замер МИРА, а не поведения: машина едет прямо с
постоянным газом, чтобы населённость не путалась с тем, как субстрат рулит.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/world_richness_probe.py
     WR_FRAMES — кадров на уровень (60) · WR_SEED — сид (0)
     WR_LEVELS — плотности через запятую (0.0,0.05,0.4,0.8)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import collections  # noqa: E402

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("WR_FRAMES", 60))
SEED = int(os.environ.get("WR_SEED", 0))
LEVELS = [float(x) for x in os.environ.get("WR_LEVELS", "0.0,0.05,0.4,0.8").split(",")]

from utils.determinism import pin  # noqa: E402

pin()
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def n_others(world):
    """Сколько ЧУЖИХ машин в мире прямо сейчас — спрашиваем сам движок, не догадываемся."""
    try:
        eng = world.env.engine
        for attr in ("traffic_manager",):
            tm = getattr(eng, attr, None)
            if tm is not None:
                v = getattr(tm, "vehicles", None)
                if v is not None:
                    return max(0, len(v) - 1)          # минус эго
        return len(getattr(eng, "get_objects", lambda: {})()) - 1
    except Exception:
        return -1


def run(traffic):
    import process.eye_field as EF
    from process.metadrive_world import MetaDriveWorld
    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=traffic)
    # ⚠ «есть хоть одна занятая клетка» ВЫРОЖДЕНО: 100% на всех уровнях, включая НОЛЬ машин
    # (занято всегда — здания, отбойники). Мерить надо ГРАДУИРОВАННО: сколько занято, насколько
    # укоротилась видимая даль, насколько поле прижало темп.
    others, blocked, blocks = [], 0, collections.Counter()
    occ_cells, d_vis, v_open, movers = [], [], [], []
    n = 0
    try:
        for _ in range(FRAMES):
            world.step(0.06, steer=0.0, throttle=0.35)
            world.render()
            others.append(n_others(world))
            f = EF.EyeField()
            f.build(world.depth, image=world.frame_hi, speed_frac=0.35,
                    semantic=world.semantic, law=world.depth_law(), dt_s=0.06)
            if f.state is None:
                continue
            n += 1
            occ_cells.append(float((f.state == 2).mean()))
            lim = getattr(f, "_limits", {}) or {}
            d_vis.append(float(lim.get("free_ahead", float("nan"))))
            v_open.append(float(getattr(f, "v_open", float("nan"))))
            movers.append(len(getattr(f, "movers", ()) or ()))
            b = str(getattr(f, "block", "none"))
            blocks[b] += 1
            if b != "none":
                blocked += 1
    finally:
        world.close()
    mn = lambda v: float(np.nanmean(v)) if v else float("nan")   # noqa: E731
    return (float(np.mean(others)) if others else float("nan"),
            max(others) if others else -1,
            mn(occ_cells), blocked / max(n, 1), blocks, n, mn(d_vis), mn(v_open), mn(movers))


def main():
    print(f"кадров на уровень {FRAMES} · сид {SEED} · уровни {LEVELS}\n")
    print(f"{'traffic':>8} {'чужих машин':>13} {'занято клеток':>15} {'видимая даль':>14} "
          f"{'v_open':>8} {'block≠none':>11}")
    res = {}
    for t in LEVELS:
        m, mx, occ, blk, blocks, n, dv, vo, mv = run(t)
        res[t] = (m, mx, occ, blk, blocks, dv, vo, mv)
        mark = "  ← умолчание" if abs(t - 0.05) < 1e-9 else ""
        print(f"{t:8.2f} {m:13.1f} {occ:14.2%} {dv:14.2f} {vo:8.3f} {blk:10.1%}{mark}")
    print()
    for t in LEVELS:
        b = res[t][4]
        if sum(b.values()):
            top = " · ".join(f"{k} {v/sum(b.values()):.0%}" for k, v in b.most_common(3))
            print(f"   traffic {t:.2f}: {top}")
    print()

    zero = res.get(0.0)
    if zero is not None:
        check("⓪ самопроверка: при traffic=0 чужих машин НЕТ", zero[1] <= 0,
              f"максимум за прогон {zero[1]}")
    hi = max(LEVELS)
    lo = 0.05 if 0.05 in res else min(LEVELS)
    check("① населённость растёт с ручкой", res[hi][0] > res[lo][0] + 0.5,
          f"{res[lo][0]:.1f} при {lo} → {res[hi][0]:.1f} при {hi}")
    check("② субстрат их ВИДИТ (занятого становится БОЛЬШЕ)",
          res[hi][2] > res[lo][2] * 1.2,
          f"занято {res[lo][2]:.2%} при {lo} → {res[hi][2]:.2%} при {hi}")
    check("②bis видимая даль УКОРАЧИВАЕТСЯ, когда впереди машины",
          res[hi][5] < res[lo][5] * 0.9,
          f"{res[lo][5]:.2f} → {res[hi][5]:.2f}")
    check("③ поле на них ОТВЕЧАЕТ (block перестаёт быть «none»)", res[hi][3] > 0.02,
          f"{res[hi][3]:.1%} против {res[lo][3]:.1%}")

    print(f"\n  {'PASS' if all(OK) else 'FAIL'} — {sum(OK)}/{len(OK)}")
    print("  ⊙ ① растёт, а ②/③ нет ⇒ дефект НАШ: населили и не увидели.")
    print("  ⊙ ① не растёт ⇒ вина мира, и «только CARLA» подтверждено замером.")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
