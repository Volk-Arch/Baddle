"""source_pair_probe — ⑩ ГЛАЗ НЕ РАЗЛИЧАЕТ ИСТОЧНИК: пара приходит от каждого из трёх.

Вход глаза есть ДВА кадра — контракт, а не режим (`Sight.paired`). Моно тихо убивает ровно
дальность (`nan`) и сведение (0), а всё остальное живёт — сломанным не выглядит. Поэтому гейт
спрашивает у КАЖДОГО источника одно и то же: `paired` истинно, `depth_px` и `verge` не `nan` и не
тождественно ноль на живых фиксациях.

    👀 стереокамера   — `stereo_camera` (мерено 08-29: paired True)
    ⏵ запись         — `carla_full` (мерено 08-29: paired True)
    🏙 CARLA          — здесь: FreeRun (нужен `CarlaUnreal.exe -RenderOffScreen`, порт 2000)

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/source_pair_probe.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

N_THICK = int(os.environ.get("SP_THICK", 8))


def source(engine: str) -> dict:
    from api.runtime import Runtime
    from process.drive_runner import FreeRun
    rt = Runtime(auto_load=False)
    fx = []
    _lm = rt.look_moment

    def look_moment(*a, **kw):
        # ⊙ живой поток смотрит мигами (09-11): фиксации мига — у быстрого пути, `feed_visual_field` он не зовёт
        m = _lm(*a, **kw)
        for f in m.get("fix_out", []):                # the record carries verge/sight at top level
            s = f.get("sight")                         # ⊙ 09-15: дальность фиксации — у её взгляда (тракт её не считает)
            from adapters.eye import _BAND_EDGES as _BE
            fx.append((float(np.nanmedian(s.disparity[:_BE[1]])) if s is not None and s.paired else None, f.get("verge")))
        return m
    rt.look_moment = look_moment
    kw = {"spawn": None, "carla_port": int(os.environ.get("CL_PORT", 2000))}
    run = FreeRun(rt, world_kw=kw, fps=20.0)
    rt._drive_run = run
    run.start()
    t0 = time.time()
    while time.time() - t0 < 120 and run.running and len(fx) < N_THICK * 2:
        if run.error:
            break
        time.sleep(0.5)
    err = run.error
    if err and run.error_tb:
        print(run.error_tb)
    paired = run.paired
    run.stop()
    d = np.array([np.nan if x[0] is None else float(x[0]) for x in fx], dtype=float)
    v = np.array([0.0 if x[1] is None else float(x[1]) for x in fx], dtype=float)
    return {"engine": engine, "error": err, "paired": paired, "fixations": len(fx),
            "depth_finite": float(np.isfinite(d).mean()) if d.size else float("nan"),
            "depth_median_px": float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan"),
            "verge_nonzero": float((np.abs(v) > 1e-9).mean()) if v.size else float("nan")}


def main():
    engines = ["carla10"]
    rows = [source(e) for e in engines]
    print("=" * 84)
    print("ГЛАЗ НЕ РАЗЛИЧАЕТ ИСТОЧНИК — пара, дальность, сведение на живых фиксациях")
    print(f"{'источник':<12}{'paired':>8}{'фиксаций':>10}{'дальность есть':>16}{'медиана px':>12}{'сведение ≠ 0':>14}")
    for r in rows:
        nm = "🏙 CARLA"
        if r["error"]:
            print(f"{nm:<12}   ⊗ мир не поднялся: {r['error']}")
            continue
        print(f"{nm:<12}{str(r['paired']):>8}{r['fixations']:>10}{r['depth_finite']:>16.0%}"
              f"{r['depth_median_px']:>12.2f}{r['verge_nonzero']:>14.0%}")
    ok = all((r["paired"] is True) and r["depth_finite"] > 0.5 and r["verge_nonzero"] > 0.5
             for r in rows if not r["error"]) and not any(r["error"] for r in rows)
    print("⇒", "PASS — пара, дальность и сведение живы на каждом источнике" if ok
          else "⊗ хотя бы один источник кормит глаз без пары или без дальности")
    print("=" * 84)


if __name__ == "__main__":
    main()
