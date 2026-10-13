"""determinism — одна и та же короткая жизнь в двух процессах с разным хэш-сидом (PYTHONHASHSEED 1 и 2) даёт тождество.

Жизнь (`carla_pair120_1002`, 40 кадров, сид `pin(12345)`): путь парво с рулём — кадр ⊕ тело ⊕ миг; тонкий и полный такт
без парво (дверь тела и стереокамер); чтение речи, её звучание и 6 с мысли; save. Отпечаток — выходы органов: след кадра, мотор,
взгляд, мир, место, химия, ход; узлы, масса, тема, окно, бой мысли; связка без часов стены. Бары:
  кадры парво тождественны · тонкий такт тождественен · мысль тождественна · связка тождественна
  (порядок хэшей — set/dict строк — не должен менять ни одного числа). Кадров, байт связки — печать."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

SET, N, TICKS = "carla_pair120_1002", 40, 30
WORLD_KEYS = ("shift", "surprise", "explained", "suppressed", "loom", "open", "away", "behind", "flow", "ground", "way",
              "shut")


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


def _fingerprint(out: str, n: int, ticks: int) -> None:
    """Ребёнок: прожить запись и записать отпечаток в `out`."""
    from house.determinism import pin
    pin(12345)
    from checks import runtime
    from checks.organism import TEXT
    from world.record import Recording

    rec = Recording(SET, n)
    rt = runtime()
    body = rt.body
    frames = []
    for i in range(min(n, rec.n)):
        fk = rec.feed_kwargs(i)
        rec.drive(body, i)
        rt.wheel.live_frame(False, 0.0, fk["law"], rec.dt, parvo=False)
        tr = rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
        mt = {}
        rt.wheel._motor_emit(mt, fk["law"])
        rt.live(rec.dt)
        w = rt.vision.world or {}
        st = rt.gaze.hold
        frames.append({"tr": _r(tr), "motor": _r(mt.get("motor")), "eye": _r(rt.gaze.eye), "dir": _r(st["dir"]),
                       "jump": _r(st["jump"]), "extent": _r(st["extent"]), "well": _r(st["well"]), "name": _r(st["name"]),
                       "conf": _r(st["conf"]), "world": _r({k: w[k] for k in WORLD_KEYS if k in w}),
                       "place": _r(rt.place._place_cur), "chem": _r(rt.loop.state.chem), "val": _r(rt.loop.state.valence),
                       "flow": _r(body.flow)})
    rt2 = runtime()                                    # тонкий и полный такт без парво — дверь тела и стереокамер
    thin = []
    for i in range(min(n, rec.n)):
        fk = rec.feed_kwargs(i)
        full = i < n // 2
        tr = rt2.feed_video_frame(rec.frame(i) if full else None, frame_right=fk["frame_right"] if full else None,
                                  depth_law=fk["law"], dt=rec.dt)
        rt2.live(rec.dt)
        thin.append({"tr": _r(tr), "eye": _r(rt2.gaze.eye), "world": _r({k: (rt2.vision.world or {}).get(k) for k in
                     ("shift", "loom", "open", "shut")}), "ask": _r(rt2.wheel._ask), "chem": _r(rt2.loop.state.chem)})
    import speech.conversation as chat
    bc = rt.substrate.belief_core
    chat.read_into_field(rt, TEXT, "user_message")
    rt.hear_out()
    rt.live(0.2 * ticks)
    thought = {"nodes": bc.n_nodes, "mass": _r(bc.mass()), "theme": rt.theme(), "window": _r(bc.window()),
               "bout": _r({k: v for k, v in rt._bout.items() if k != "path"}), "path": _r(rt._bout["path"])}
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
    return bars


if __name__ == "__main__":                             # ребёнок: determinism.py <out.json> <кадров> <мигов>
    sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    os.chdir(sys.path[0])
    sys.stdout.reconfigure(encoding="utf-8")
    _fingerprint(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
