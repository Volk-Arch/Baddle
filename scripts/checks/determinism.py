"""determinism — одна и та же короткая жизнь в двух процессах с разным хэш-сидом (PYTHONHASHSEED 1 и 2) даёт тождество.

Жизнь (`carla_pair120_1002`, 40 кадров, сид `pin(12345)`): запись дверью, как живьём — тонкий такт ⊕ парво ⊕ часы; тонкий такт на каждом
кадре, кадр пары — на первой половине (дверь тела ⊕ дверь света); чтение речи, её звучание и 6 с мысли; save. Отпечаток — выходы органов: след кадра, мотор,
взгляд, шаг поля (неожиданность · саккада · ход держимого — обёрткой `Vision.see`), путь, вещь и место, что глаз и вид
ведут (`driven`), ход; узлы, масса (`checks.mass`), тема, окно, осевшие бои мысли (события `settled`); связка без часов
стены. Бары:
  кадры парво тождественны · тонкий такт тождественен · мысль тождественна · связка тождественна
  (порядок хэшей — set/dict строк — не должен менять ни одного числа). Кадров, байт связки — печать.
  МЕТРЫ ×2 (пре-рег. 10-21): та же жизнь, все длины и ускорения закона источника удвоены (`METRE_KEYS`; ×2 в двоичной
  плавающей точке точен, ручка — в обёртке реплея, не в органе) — кадры и тонкий такт тождественны: тело мерит своими
  единицами (высоты глаза, базы глаз), цифру сдвинет лишь метр, просочившийся в орган."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

SET, N, TICKS = "carla_pair120_1002", 40, 30
WORLD_KEYS = ("loom", "open", "flow", "way")               # показание пути (`Cone.reading`)
#: ключи закона источника в метрах и м/с² — калибровка «без метров» их удваивает
METRE_KEYS = ("eye_h", "baseline", "pivot", "otolith", "half", "gravity", "g_lon", "g_lat")


def _r(x):
    """В JSON без потерь: числа numpy — в питоновские, неизвестное — именем типа."""
    import numpy as np
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(repr(float(x))) if np.isfinite(x) else str(float(x))
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _r(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _r(x.tolist())
    return str(type(x).__name__)


def _watch(rt) -> dict:
    """Шаг поля дома `rt` — обёрткой зрения (`Vision.see`), по выходам снимка мига: неожиданность, саккада, ход держимого
    (`InnerEye.held_shift`); до первого взгляда — None."""
    seen = {"surprise": None, "saccade": None, "held": None}
    _see = rt.vision.see

    def see(*a, **kw):
        m = _see(*a, **kw)
        seen.update(surprise=m["surprise"], saccade=m["saccade"], held=m["field"].held_shift())
        return m
    rt.vision.see = see
    return seen


def _fingerprint(out: str, n: int, ticks: int) -> None:
    """Ребёнок: прожить запись и записать отпечаток в `out`."""
    from checks import pin
    pin(12345)
    from checks import mass, runtime
    from checks.organism import TEXT
    from memory.field import THING
    from world.record import Recording
    from world.sources import replay

    rec = Recording(SET, n)
    if os.environ.get("DET_METRE") == "2":             # калибровка «без метров»: мир удвоен в обёртке, орган тот же
        law_at = rec.law_at
        rec.law_at = lambda i: {k: (2.0 * v if k in METRE_KEYS else v) for k, v in law_at(i).items()}
    rt = runtime()
    watched = _watch(rt)
    frames = []
    for i in range(min(n, rec.n)):
        tr = replay(rt, rec, i)
        r = rt.path.reading or {}
        frames.append({"tr": _r(tr), "eye": _r(rt.gaze.eye), "dir": _r(rt.gaze.held),
                       "jump": _r(rt.gaze.jump), "thing": _r(rt.substrate.belief_core.driven(THING)),
                       "world": _r({**watched, **{k: r[k] for k in WORLD_KEYS if k in r}}),
                       "place": _r(rt.place.where()),
                       "flow": _r(rt.body.flow)})
    rt2 = runtime()                                    # дверь тела — всегда, дверь света — на первой половине
    watched2 = _watch(rt2)
    import numpy as np
    step = float(np.median(np.diff(rec.t[:rec.n])))    # ровный шаг — медиана записи
    thin = []
    for i in range(min(n, rec.n)):
        fk = rec.feed_kwargs(i)
        full = i < n // 2
        m = rt2.thin(fk["law"], False, step)
        tr = {**(rt2.see(rec.frame(i), fk["frame_right"], fk["law"], step) if full else {}), "motor": m}
        rt2.live(step)
        r2 = rt2.path.reading or {}
        thin.append({"tr": _r(tr), "eye": _r(rt2.gaze.eye),
                     "world": _r({"held": watched2["held"], **{k: r2[k] for k in ("loom", "open") if k in r2}}),
                     "steer": _r(rt2.acts.steer)})
    import queue
    import speech.conversation as chat
    bc = rt.substrate.belief_core
    heard = queue.Queue()
    rt.subscribe(heard)                                # мысль слышится снаружи — событиями, как её слышит интерфейс
    chat.read_into_field(rt, TEXT, "user_message")
    rt.hear_out()
    rt.live(0.2 * ticks)
    rt.unsubscribe(heard)
    settled = []
    while not heard.empty():
        e = heard.get()
        if e["kind"] == "settled":
            settled.append({k: e[k] for k in ("path", "at", "seconds", "itog")})
    thought = {"nodes": int(bc.live.sum()), "mass": _r(mass(bc)), "theme": rt.theme(), "window": _r(bc.window()),
               "settled": _r(settled)}
    p = os.path.join(tempfile.mkdtemp(), "fp.json")
    rt.save(p)
    with open(p, encoding="utf-8") as f:
        b = json.load(f)
    b.pop("saved_at", None)                            # часы стены — не жизнь
    for t in b.get("turns") or []:
        t.pop("ts", None)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"frames": frames, "thin": thin, "thought": thought, "bundle": b}, f, ensure_ascii=False)


def _first_diff(x, y, path="") -> "str | None":
    """Первое расхождение двух деревьев JSON → путь и значения | None."""
    if type(x) is not type(y):
        return f"{path}: тип {type(x).__name__} ≠ {type(y).__name__}"
    if isinstance(x, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                return f"{path}/{k}: ключ только в {'первом' if k in x else 'втором'}"
            d = _first_diff(x[k], y[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(x, list):
        if len(x) != len(y):
            return f"{path}: длина {len(x)} ≠ {len(y)}"
        for i, (u, v) in enumerate(zip(x, y)):
            d = _first_diff(u, v, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(x, float) and x != x and y != y:     # NaN связки = NaN: прежний отпечаток сравнивал её текстом
        return None
    return None if x == y else f"{path}: {str(x)[:60]} ≠ {str(y)[:60]}"


def run(ctx) -> list:
    from checks import PY, ROOT, Bar
    if not os.path.isdir(os.path.join(ROOT, "media", SET)):
        return [Bar("determinism", f"записи {SET} нет — пропущено", "", None)]
    d = tempfile.mkdtemp()
    fps = []
    for seed in ("1", "2"):                            # по очереди: GPU общий
        out = os.path.join(d, f"fp{seed}.json")
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONIOENCODING="utf-8", BADDLE_AUTO_LOAD="0")
        p = subprocess.run([PY, os.path.abspath(__file__), out, str(N), str(TICKS)], cwd=ROOT, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0 or not os.path.exists(out):
            tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["?"]
            return [Bar(f"жизнь с PYTHONHASHSEED={seed}", f"упала: {tail[0][:140]}", "живёт", False)]
        with open(out, encoding="utf-8") as f:
            fps.append(json.load(f))
    a, b = fps
    bars = [Bar("прожито: кадров · байт связки",
                f"{len(a['frames'])} · {len(json.dumps(a['bundle'], sort_keys=True, ensure_ascii=False))}", "", None)]
    for key, name in (("frames", "кадры парво"), ("thin", "тонкий такт"), ("thought", "мысль"), ("bundle", "связка")):
        diff = _first_diff(a[key], b[key], key)
        bars.append(Bar(f"{name}: хэш-сид 1 = 2", "тождество" if diff is None else diff, "тождество", diff is None))
    out = os.path.join(d, "fp_metre.json")
    env = dict(os.environ, PYTHONHASHSEED="1", PYTHONIOENCODING="utf-8", BADDLE_AUTO_LOAD="0", DET_METRE="2")
    p = subprocess.run([PY, os.path.abspath(__file__), out, str(N), str(TICKS)], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0 or not os.path.exists(out):
        tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["?"]
        return bars + [Bar("жизнь с метрами ×2", f"упала: {tail[0][:140]}", "живёт", False)]
    with open(out, encoding="utf-8") as f:
        m = json.load(f)
    for key, name in (("frames", "кадры парво"), ("thin", "тонкий такт")):
        diff = _first_diff(a[key], m[key], key)
        bars.append(Bar(f"{name}: метры ×2 = 1", "тождество" if diff is None else diff, "тождество", diff is None))
    return bars


if __name__ == "__main__":                             # ребёнок: determinism.py <out.json> <кадров> <мигов>
    sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    os.chdir(sys.path[0])
    sys.stdout.reconfigure(encoding="utf-8")
    _fingerprint(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
