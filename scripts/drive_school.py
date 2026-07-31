"""drive_school — школа вождения в песочнице, и КРИВАЯ, по которой видно, учится ли она.

Roadmap-пункт «прогретый снапшот»: ступени песочницы (чистый темп → светофоры → город) → bundle,
которым дальше грузятся живые заезды. Но прогрев сам по себе ничего не доказывает: субстрат может
нажить мегабайты памяти и не поехать лучше. Поэтому школа печатает КРУГ ЗА КРУГОМ, а не итог.

⚠ ЛОВУШКА, ради которой таблица такая широкая. Аварии падают ДВУМЯ способами: научился держать
полосу — или перестал ехать. Первый способ хороший, второй — тот же ноль аварий, что уже был на
холодной CARLA (газ снят 80-96%, машина почти стоит, «0 аварий» пусто). Поэтому рядом с авариями
всегда стоят СКОРОСТЬ и ВРЕМЯ КРУГА: кривая засчитывается, только если аварии падают, а темп нет.

Ступени (`lights` — это ручка самого мира, не наша надстройка):
  · чистый темп — lights=[]: светофоров нет вовсе, вопрос один — держать полосу;
  · светофоры  — lights=None: таймерный светофор, добавляется «стоять на красный»;
  · город      — city=True: резкие 90° повороты + поперечный трафик и пешеходы.

Снапшот пишется в data/v2/warm_school.json. RESUME=1 — продолжить с уже нажитого (ступени можно
гонять по одной), иначе школа начинается с чистого субстрата.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_school.py [ступень…] [--laps N]
     ступени: темп · светофоры · город (по умолчанию все три)
"""
import os
import sys
import time
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py

SNAPSHOT = os.path.join(_ROOT, "data", "v2", "warm_school.json")
LAPS = int(os.environ.get("SCHOOL_LAPS", 10))
# круг ≈ 20 сим-с, а lockstep идёт ~0.35× реального времени — потолок держит ступень от зависания,
# если субстрат встал колом и круги перестали замыкаться вовсе
STAGE_CAP_S = float(os.environ.get("SCHOOL_CAP_S", 900))

# биты латча мира (`MetaDriveWorld.take_hits` → kinds); стена по умолчанию не поставлена
_CRASH_KINDS = {1: "съезд", 2: "красный", 4: "встречка", 8: "поперечная", 16: "пешеход", 32: "стена"}

STAGES = {
    "темп":       {"lights": [],   "city": False, "seed": 0},
    "светофоры":  {"lights": None, "city": False, "seed": 1},
    "город":      {"lights": None, "city": True,  "seed": 2},
}


def _organs(rt):
    """Чем субстрат стал богаче. Считаю по САМОМУ бандлу, а не по приватным полям органов: снапшот
    — это ровно то, что переживёт перезагрузку, и врать про рост он не может."""
    b = rt._bundle()

    def _sub(d, *path):
        for k in path:
            d = (d or {}).get(k) if isinstance(d, dict) else None
        return len(d) if isinstance(d, (dict, list)) else 0

    def _wave(d, key):        # орган-BeliefCore: живой слой + консолидированный
        return _sub(d, key, "resident_nodes") + _sub(d, key, "durable_chunks")

    sm = b.get("scene_map") or {}
    return {
        "мест": _sub(b, "route_places", "proto"),
        "видов": _wave(sm, "views"),
        "перегонов": _wave(sm, "stretches"),
        "предметов": _sub(b, "object_organ", "protos"),
        "актов": _sub(b, "action_log", "entries"),
        "снимков": len(rt.substrate.phase_memory),
    }


def run_stage(rt, name: str, cfg: dict, laps: int) -> list:
    from process.drive_runner import DriveRun
    from process.metadrive_world import MetaDriveWorld

    world = MetaDriveWorld(w=256, h=144, lights=cfg["lights"], city=cfg["city"], seed=cfg["seed"])
    run = DriveRun(rt, world, frame_dt=0.18, thin_dt=0.06)
    rt._drive_run = run
    # ЧЕМ именно авария была. `lap_crashes` складывает съезд с полотна, встречку и — в городе —
    # поперечную машину с пешеходом, поэтому «в городе аварий вдвое» ничего не объясняет: там просто
    # больше источников. Мир уже различает их битами, но маску вычитывает РАННЕР, а не проба, — так
    # что подслушиваю его чтение, ничего не меняя в тракте.
    kinds = Counter()
    _take = world.take_hits

    def take_hits():
        out = _take()
        m = int(out[2] or 0) if len(out) > 2 else 0
        for bit, name in _CRASH_KINDS.items():
            if m & bit:
                kinds[name] += 1
        return out
    world.take_hits = take_hits
    print(f"\n=== ступень «{name}» · {laps} кругов ===", flush=True)
    print(f"{'круг':>5}{'время':>8}{'аварий':>8}{'красных':>9}"
          f"{'|x| полосы':>12}{'скорость':>10}{'газ':>7}", flush=True)

    rows, acc, light = [], [], []
    prev_lap, t0 = 0, time.time()
    run.start()
    while run.running and len(rows) < laps and (time.time() - t0) < STAGE_CAP_S:
        time.sleep(0.1)
        mot = run.motor or {}
        thr = float(mot.get("throttle", 0.0))
        acc.append((abs(float(world.car_x)), float(world.speed), thr))
        # ⚠ «нарушений красного» СЧИТАТЬ БЕСПОЛЕЗНО: линия пересекается ~раз в круг, красный горит
        # пятую часть времени, значит и слепой водитель наберёт 0-2 за десять кругов. Ноль тут ничего
        # не отличает. Поведение же меряется каждым кадром: ГАЗ на подъезде к красному против газа
        # на подъезде к зелёному. Стоящая у красного машина линию не пересекает вовсе (light_dist
        # убывает со скоростью), так что торможение видно как раз в этих кадрах.
        light.append((str(world.light_color), float(world.light_dist), thr))
        if world.lap != prev_lap:
            prev_lap = world.lap
            a = np.array(acc) if acc else np.zeros((1, 3))
            acc = []
            row = {
                "круг": world.lap, "время": world.last_lap_time,
                "аварий": world.last_lap_crashes, "красных": world.last_lap_reds,
                "полоса": float(a[:, 0].mean()), "скорость": float(a[:, 1].mean()),
                "газ": float((a[:, 2] > 0.05).mean()),
            }
            rows.append(row)
            print(f"{row['круг']:>5}{row['время']:>8.1f}{row['аварий']:>8}{row['красных']:>9}"
                  f"{row['полоса']:>12.3f}{row['скорость']:>10.3f}{row['газ']:>7.0%}", flush=True)
    run.stop()
    if run.error:
        print(f"  ⚠ ошибка цикла: {run.error}", flush=True)
    if len(rows) < laps:
        print(f"  ⚠ ступень не добрала кругов ({len(rows)}/{laps}) за {time.time() - t0:.0f}s "
              f"стены — субстрат почти не едет", flush=True)
    tot = sum(kinds.values())
    if tot:
        print("  чем была авария: " + " · ".join(
            f"{k} {v} ({v / tot:.0%})" for k, v in kinds.most_common()), flush=True)
    _light_readout(light)
    return rows


def _light_readout(light: list, near: float = 2.5) -> None:
    """Тормозит ли перед КРАСНЫМ — по газу на подъезде, а не по редким нарушениям."""
    red = [t for c, d, t in light if c == "red" and d <= near]
    green = [t for c, d, t in light if c == "green" and d <= near]
    if len(red) < 10 or len(green) < 10:
        print(f"  светофор: подъездов мало (красных кадров {len(red)}, зелёных {len(green)}) — "
              f"сказать нечего", flush=True)
        return
    r, g = float(np.mean(red)), float(np.mean(green))
    print(f"  светофор: газ у КРАСНОГО {r:.3f} ({len(red)} кадров) против "
          f"{g:.3f} у зелёного ({len(green)}) — "
          f"{'тормозит' if r < g * 0.6 else 'красный акт не двигает'}", flush=True)


def verdict(name: str, rows: list) -> None:
    """Первая треть против последней — но ПРОТИВ СОБСТВЕННОГО РАЗБРОСА, а не против нуля.

    ⚠ Первая версия объявляла «УЧИТСЯ» при падении аварий на 1.0 — при том, что круг в круг они
    гуляют от 1 до 22. Разницу внутри шума нельзя судить абсолютно: нужен масштаб, и он тут же,
    в самих кругах. Поэтому бар — 2·SE разности средних, а когда наблюдённая разница его не берёт,
    печатается, СКОЛЬКО кругов её бы разрешило: «плоско» и «мало данных» — разные утверждения.
    """
    if len(rows) < 6:
        print(f"  [{name}] кругов мало для кривой ({len(rows)})", flush=True)
        return
    k = len(rows) // 3
    a, b = rows[:k], rows[-k:]

    def m(rs, key):
        return float(np.mean([r[key] for r in rs]))
    cr = np.array([r["аварий"] for r in rows], dtype=float)
    sd = float(cr.std(ddof=1))
    d = m(b, "аварий") - m(a, "аварий")
    se = sd * float(np.sqrt(2.0 / k)) if k else float("inf")
    if abs(d) < 2 * se:
        need = int(np.ceil(8 * sd * sd / max(d * d, 1e-9))) if abs(d) > 1e-9 else 0
        tag = (f"неотличимо от шума (Δ{d:+.1f} против 2·SE {2 * se:.1f}; "
               f"разрешил бы круг{'ов' if need != 1 else ''} по ~{need} на треть)"
               if need and need < 10000 else
               f"неотличимо от шума (Δ{d:+.1f} против 2·SE {2 * se:.1f})")
    elif d < 0:
        tag = ("УЧИТСЯ" if m(b, "скорость") - m(a, "скорость") > -0.05
               else "ВСТАЛ — аварии упали вместе с темпом")
    else:
        tag = "ХУЖЕ"
    print(f"  [{name}] аварий {m(a, 'аварий'):.1f} → {m(b, 'аварий'):.1f} (σ круга {sd:.1f}) · "
          f"скорость {m(a, 'скорость'):.3f} → {m(b, 'скорость'):.3f} · "
          f"полоса {m(a, 'полоса'):.3f} → {m(b, 'полоса'):.3f}\n"
          f"           {tag}", flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    laps = LAPS
    for i, a in enumerate(sys.argv[1:]):
        if a == "--laps" and i + 1 < len(sys.argv[1:]):
            laps = int(sys.argv[1:][i + 1])
    order = [s for s in args if s in STAGES] or list(STAGES)

    from api.runtime import Runtime
    resume = os.environ.get("RESUME") == "1" and os.path.exists(SNAPSHOT)
    rt = Runtime(data_path=SNAPSHOT, auto_load=resume) if resume else Runtime(auto_load=False)
    print(f"школа · ступени {order} · {laps} кругов каждая · "
          f"{'ПРОДОЛЖАЕМ с ' + SNAPSHOT if resume else 'с чистого субстрата'}", flush=True)
    print(f"старт: {_organs(rt)}", flush=True)

    all_rows = {}
    for name in order:
        all_rows[name] = run_stage(rt, name, STAGES[name], laps)

    print("\n=== кривая ===", flush=True)
    for name, rows in all_rows.items():
        verdict(name, rows)

    res = rt.save(SNAPSHOT)
    print(f"\nснапшот: ok={res.get('ok')} · {res.get('bytes', 0) / 1024 / 1024:.1f} МБ · {SNAPSHOT}")
    print(f"нажито: {_organs(rt)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
