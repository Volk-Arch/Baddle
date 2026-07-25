"""free_run_probe — let the substrate live unattended, and look for DEGRADATION.

The roadmap's «длинный free-run» item, in-process (no server): tick a warm substrate for N minutes
with its autonomous life running and nobody talking to it, sampling what could rot. It also happens
to be the first long look at the new default — S2 no longer teaches the wave (07-23), so memory now
grows only from what is lived, and «does it starve» is exactly the question a long run answers that
three chat turns cannot.

What counts as rot, defined BEFORE the run so the reading can't be talked into being fine:
  · memory unbounded, or grown by ONE source that swamps the rest
  · a chem axis PINNED at its clip for a long stretch (0.05 / 1.45) — a saturated axis is dead
  · aux[0] (felt tone) stuck at an extreme rather than moving
  · exceptions during ticks
  · no autonomous thought at all across the whole run — a substrate that never speaks to itself

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/free_run_probe.py [minutes]
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
SAMPLE_S = 30.0


def main():
    corpus = os.path.join(_ROOT, "data", "v2", "_self_scratch.json")
    if os.path.exists(corpus):
        os.environ["BADDLE_DATA_PATH"] = corpus
    from api.runtime import Runtime
    rt = Runtime(auto_load=True)
    mem = rt.substrate.phase_memory
    print(f"free-run {MINUTES:.0f} мин · s2_teaches={getattr(rt, 's2_teaches', None)} · "
          f"старт: {len(mem)} снимков, граф {len(rt.graph.nodes)} узлов", flush=True)

    t0 = time.time()
    nxt = t0 + SAMPLE_S
    errs, ticks, samples = 0, 0, []
    thoughts = 0
    _emit = getattr(rt, "_emit_event", None)

    def _spy(kind, payload=None):
        nonlocal thoughts
        if kind in ("thought", "inner_voice"):
            thoughts += 1
        if _emit:
            return _emit(kind, payload)

    rt._emit_event = _spy
    while time.time() - t0 < MINUTES * 60.0:
        try:
            rt.tick(1)
            ticks += 1
        except Exception as e:
            errs += 1
            if errs <= 3:
                print(f"   ⚠ tick error: {type(e).__name__}: {e}", flush=True)
        if time.time() >= nxt:
            nxt += SAMPLE_S
            st = rt.loop.state
            by: dict = {}
            for s in mem._snapshots:
                k = str((s.context or {}).get("source", "—"))
                by[k] = by.get(k, 0) + 1
            samples.append({
                "t": round(time.time() - t0),
                "mem": len(mem), "graph": len(rt.graph.nodes),
                "chem": [round(float(x), 3) for x in st.chem],
                "aux0": round(float(st.aux[0]), 3),
                "by": by, "thoughts": thoughts,
            })
            s = samples[-1]
            print(f"   t={s['t']:>4}s  память {s['mem']:>5}  граф {s['graph']:>5}  "
                  f"chem {s['chem']}  aux0 {s['aux0']:+.3f}  мыслей {s['thoughts']}", flush=True)

    print(f"\n=== итог: {ticks} тиков, {errs} ошибок ===")
    if not samples:
        print("   INCONCLUSIVE — прогон короче одной выборки")
        return 1
    chem = np.array([s["chem"] for s in samples])
    aux = np.array([s["aux0"] for s in samples])
    pinned = [i for i in range(chem.shape[1])
              if np.mean((chem[:, i] <= 0.051) | (chem[:, i] >= 1.449)) > 0.5]
    mem_grow = samples[-1]["mem"] - samples[0]["mem"]
    src_last = samples[-1]["by"]
    lang = src_last.get("language_voiced", 0)
    print(f"   память {samples[0]['mem']} → {samples[-1]['mem']} (+{mem_grow}) · по источникам: {src_last}")
    print(f"   эхо языка в памяти: {lang} снимков "
          f"({'ОЖИДАЕМО 0 при выключенном эхе' if lang == 0 else '⚠ эхо всё же пишет'})")
    print(f"   aux0 разброс {aux.min():+.3f}…{aux.max():+.3f} (σ={aux.std():.3f})")
    print(f"   химия прижата к клипу: {pinned or 'нет'}")
    print(f"   автономных мыслей: {samples[-1]['thoughts']}")
    ok = (errs == 0 and not pinned and float(aux.std()) > 1e-4)
    print(f"\n   {'PASS' if ok else 'FAIL'} — без ошибок, ни одна ось не насыщена, тон живой")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
