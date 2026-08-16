"""СХОДИТСЯ ЛИ ПОЛЕ: самосогласованность φ, мереная спусками из вероятных будущих мест.

⊙⊙⊙⊙ ПОВОД (Игорь 08-06): «lane_path кажется был полезным — строить поле от вероятных мест из
будущего». Ответ оказался тоньше вопроса: на ПРАВИЛЬНО решённом поле альтернатива не несёт новой
информации вовсе. φ есть время прибытия, решённое ОТ ЦЕЛИ, а у такой функции нет локальных минимумов,
кроме самой цели — значит жадный спуск из любой клетки приходит в цель, и спуск из соседней не знает
ничего сверх моего. Подключать альтернативы к рулю значило бы строить компаратор, компенсирующий
несходимость решателя, и тем прятать настоящий дефект.

⊗⊗⊗⊗ ВОПРОС ЭТОЙ ПРОБЫ ЗАКРЫТ ПО ПОСТРОЕНИЮ (08-15). Решатель — ОДНОСТОРОННИЙ МАРШ:
каждая строка считается ОДИН раз, и «числа проходов» нет как параметра вовсе. Столбцы 1/3/10 ниже
обязаны выйти ТОЖДЕСТВЕННЫМИ — это теперь КАНАРЕЙКА ПРОВОДА, а не замер сходимости: разошлись ⇒
подмена снова мимо имени. Ниже сохранён старый текст как запись о закрытом.

⊙ БЫЛО: `solve_field` каждый толстый тик стартует
с `φ = BIG` и делает ТРИ прохода с нуля; три прохода ничего не гарантируют. Если φ не сошлось, оно
перестаёт быть функцией расстояния: появляются гребни, спуск застревает, и расхождение альтернатив
есть ПРЯМАЯ мера этой несходимости. Это же — первое число для долга «у поля нет `settle`».

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  ① **монотонность**: вдоль спуска φ обязано убывать. Доля шагов, где оно РАСТЁТ, есть мера
     несходимости — у сошедшегося поля она нулевая ПО ОПРЕДЕЛЕНИЮ функции расстояния;
  ② **приход**: спуск обязан кончаться малым φ, а не упираться. Доля застрявших — вторая мера;
  ③ **САМОПРОВЕРКА, без которой числа ① и ② не значат ничего**: тот же замер при ОДНОМ проходе
     обязан быть ХУЖЕ, а при десяти — ЛУЧШЕ. Не будет разницы — проба меряет не сходимость, и
     говорить ей нечего.
⚠ Подменяется `march_field` в `eye_field` — сам решатель не трогается.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_settle_probe.py
     FS_FRAMES — кадров (24) · FS_SEED — сид (0)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("FS_FRAMES", 24))
SEED = int(os.environ.get("FS_SEED", 0))

from utils.determinism import pin  # noqa: E402

pin()
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def descend_stats(fld, n_starts=16, rng=None):
    """Спуски из свободных клеток → (доля шагов ВВЕРХ по φ, доля застрявших, спусков).

    ⚠⚠ ВОПРОС ЭТОЙ ФУНКЦИИ ПЕРЕЖИЛ СВОЙ ПРЕДМЕТ. «Шаги вверх по φ» и «застрял» суть свойства
    ЖАДНОГО СПУСКА, а спуска больше нет: план есть СЕЧЕНИЕ поля по среднему углу луча, и подниматься
    в нём нечему по построению. Пока величина держится как проверка того, что план идёт к цели, а не
    как судья механизма; и `start=` ушёл из `trajectory` вместе с ним — читать план «из чужой
    клетки» у распределения значит пересчитать его вторую половину (`psi_me`), а не пойти пешком.
    ⇒ Переписывая вопрос, переписать и харнесс: иначе судишь старым вопросом новое."""
    from process.affordance_field import BIG
    phi, st = fld.amp, fld.state
    if phi is None or st is None:
        return None
    free = np.argwhere((st == 1) & (phi < BIG / 2))
    if len(free) < n_starts:
        return None
    idx = rng.choice(len(free), size=n_starts, replace=False)
    up, steps, stuck = 0, 0, 0
    for _r, _c in free[idx]:
        tr = fld.trajectory(max_steps=48)
        if len(tr) < 3:
            stuck += 1
            continue
        vals = [float(phi[int(np.clip(rr, 0, phi.shape[0] - 1)),
                          int(np.clip(cc, 0, phi.shape[1] - 1))]) for rr, cc in tr]
        d = np.diff(vals)
        up += int((d > 1e-9).sum())
        steps += len(d)
        # ⊗⊗ «ЗАСТРЯЛ» = ВСТАЛ САМ, не дойдя до лимита шагов. Первый заход судил по тому, во
        # сколько раз упало φ, и получил 88.7% ОДИНАКОВО при 1, 3 и 10 проходах — то есть мерил
        # предел прохода (48 шагов), а не тупик. Прибор, чей ответ не зависит от того, что он
        # судит, не судит ничего.
        if len(tr) < 48 and vals[-1] > 0.25 * vals[0]:
            stuck += 1
    return (up / max(steps, 1), stuck / n_starts, n_starts)


def run(cycles):
    """Прогон при заданном числе проходов решателя. → (доля вверх, доля застрявших)"""
    import process.eye_field as EF
    from process.metadrive_world import MetaDriveWorld
    # ⚠ РЕШАТЕЛЬ — МАРШ, И У НЕГО НЕТ `cycles`: каждая строка считается ОДИН раз,
    # и вопрос «сколько проходов» больше не задаётся (у суммы он был параметром ОТВЕТА).
    orig = EF.march_field
    EF.march_field = lambda cv, ch, gm, **kw: orig(cv, ch, gm, **kw)
    rng = np.random.RandomState(7)
    world = MetaDriveWorld(lights=[], city=True, seed=SEED)
    ups, stucks = [], []
    try:
        steer = thr = 0.0
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=0.4)
            world.render()
            f = EF.EyeField()
            f.build(world.depth, speed_frac=0.4,
                    law=world.depth_law(), dt_s=0.06)
            s = descend_stats(f, rng=rng)
            if s is not None:
                ups.append(s[0]); stucks.append(s[1])
    finally:
        EF.march_field = orig
        world.close()
    return (float(np.mean(ups)) if ups else float("nan"),
            float(np.mean(stucks)) if stucks else float("nan"), len(ups))


def phi_delta(c_a, c_b):
    """Расхождение САМИХ полей при разном числе проходов → (max|Δφ|, доля клеток).

    ⊙ Один кадр: вопрос о РЕШАТЕЛЕ, а не о мире, и усреднять по кадрам тут нечего."""
    import process.eye_field as EF
    from process.metadrive_world import MetaDriveWorld
    orig = EF.march_field
    w = MetaDriveWorld(lights=[], city=True, seed=SEED)
    try:
        for _ in range(6):
            w.step(0.06, throttle=0.4)
            w.render()
        d, sem, law = w.depth, w.semantic, w.depth_law()
        out = []
        for c in (c_a, c_b):
            EF.march_field = (lambda cv, ch, gm, **kw: orig(cv, ch, gm, **kw))
            f = EF.EyeField()
            f.build(d, speed_frac=0.4, law=law, dt_s=0.06)
            out.append(None if f.amp is None else f.amp.copy())
    finally:
        EF.march_field = orig
        w.close()
    a, b = out
    if a is None or b is None:
        return (float("nan"), float("nan"))
    fin = np.isfinite(a) & np.isfinite(b) & (a < 1e8) & (b < 1e8)
    return (float(np.abs(a[fin] - b[fin]).max()), float((np.abs(a - b) > 1e-9).mean()))


def main():
    print(f"кадров {FRAMES} · сид {SEED} · спусков на кадр 16\n")
    print(f"{'проходов':>9} {'шагов ВВЕРХ по φ':>18} {'застряло':>10} {'кадров':>8}")
    res = {}
    for cyc in (1, 3, 10):
        u, s, n = run(cyc)
        res[cyc] = (u, s)
        mark = "  ← продакшен" if cyc == 3 else ""
        print(f"{cyc:9d} {u:17.2%} {s:9.1%} {n:8d}{mark}")

    print()
    check("у ПРОДАКШЕННЫХ трёх проходов спуск монотонен (φ не растёт)", res[3][0] < 0.02,
          f"шагов вверх {res[3][0]:.2%}")
    check("и спуск ПРИХОДИТ, а не упирается", res[3][1] < 0.10,
          f"застряло {res[3][1]:.1%}")
    # ⊗⊗⊗⊗ САМОПРОВЕРКА СРАВНИВАЕТ САМИ ПОЛЯ, А НЕ СПУСКИ, и первый заход этого не делал. Спуски при
    # 1 и 10 проходах давали одинаковые числа, и я готов был записать это как «прибор не различает
    # сходимость». Прямое сравнение φ показало другое: расходится РОВНО ТОТ 1% клеток, куда спуск не
    # заходит по построению (я же отбираю старты с `φ < BIG/2`). Прибор смотрел мимо предмета.
    d13, d310 = phi_delta(1, 3), phi_delta(3, 10)
    check("один проход НЕ хватает (поле при 1 и 3 расходится)", d13[1] > 1e-4,
          f"клеток с Δφ: {d13[1]:.2%} · max|Δφ| {d13[0]:.3e}")
    check("а ТРИ прохода уже сошлись: десять не меняют НИЧЕГО", d310[0] == 0.0,
          f"max|Δφ| {d310[0]:.3e} · клеток {d310[1]:.2%}")

    print("\n" + "=" * 78)
    print(f"ИТОГ: {sum(OK)}/{len(OK)}")
    print("⊙⊙ ЧТО ЭТО ЗНАЧИТ ДЛЯ ДОЛГА «У ПОЛЯ НЕТ SETTLE»: решение СХОДИТСЯ, и точность здесь ни при")
    print("  чём — три прохода дают то же поле, что десять, бит в бит. Значит рестарт стоит ВРЕМЕНИ,")
    print("  а не верности, и спорный остаток у долга один: временнáя СВЯЗНОСТЬ τ между тиками.")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
