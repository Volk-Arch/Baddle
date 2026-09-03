"""lived_judge_probe — ② СУДЬЯ ВОЖДЕНИЯ ЕСТЬ ПРОЖИТОЕ, и он обязан различать три способа прожить.

⊗ Вычисленный курс на точку впереди построен и снесён 08-31 как чужая математика (`planning/
rejected.md`): зелёный по всем чтениям — и не вопрос субстрата. Здесь судья собран ТОЛЬКО из того,
что субстрат прожил сам, и ни одна величина не берётся у геометрии мира:

  неожиданность   `InnerEye.step` — чего поле, перенесённое ходом мира, НЕ объяснило в прямом взгляде
                  кадра (`world` у `feed_visual_field`); ⊗ по фиксациям — нет: там тонкое необъяснено
                  по построению, и 09-02 это дало ≈ 1 у всех троих
  невязка акта    |объявленный поворот − ход, прочитанный из биения| (рад) — «ждал X, мир сдвинулся Y»;
                  пока тело поворот не объявляет — пусто, и это честно
  темп            собственная интегрированная скорость тела / проектная (`Stream.body.pace`)
  вестибуляр      |g_lon| · |g_lat| · |yaw_rate| — закон источника, датчик, не арифметика
  боль            удары (hits кольца) в минуту

Три условия на ЖИВОЙ CARLA (порт 2000), по CL_SECONDS секунд каждое, один и тот же субстрат:
  AUTOPILOT   машину ведёт мир (`BADDLE_AUTOPILOT=1` у хоста) — умелый водитель
  SUBSTRATE   свой руль субстрата (сегодня — блуждание Орнштейна-Уленбека)
  STANDING    педаль −1, руль 0 — «тёмная комната»

⚠ ПРЕ-РЕГИСТРАЦИЯ. Судья есть ПАРА (предсказуемо, ехал), и складывать её в одно число нельзя:
  · AUTOPILOT обязан дать неожиданность НИЖЕ, чем SUBSTRATE, при темпе не ниже;
  · STANDING даст самую низкую неожиданность при темпе ≈ 0 — и НЕ должен читаться как лучший.
Если у автопилота неожиданность не ниже, судья не различает прожитое, и строить руль (⑤) на нём нельзя.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lived_judge_probe.py
     CL_SECONDS — длительность условия (75) · CL_PORT — порт CARLA (2000)
     CL_ONLY=autopilot|substrate|standing — одно условие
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

SECONDS = float(os.environ.get("CL_SECONDS", 75))
PORT = int(os.environ.get("CL_PORT", 2000))
ONLY = os.environ.get("CL_ONLY")


def live(condition: str) -> dict:
    from api.runtime import Runtime
    from process.drive_runner import FreeRun
    if condition == "autopilot":
        os.environ["BADDLE_AUTOPILOT"] = "1"
    else:
        os.environ.pop("BADDLE_AUTOPILOT", None)
    rt = Runtime(auto_load=False)
    rec = {"surprise": [], "explained": [], "act_res": [], "pace": [], "g_lon": [], "g_lat": [],
           "yaw": [], "hits": 0, "ticks": 0, "thick": 0, "t0": None}

    _fvf = rt.feed_visual_field

    def feed_visual_field(*a, **kw):
        res = _fvf(*a, **kw)
        # ⊙ ПРОЖИТОЕ КАДРА, А НЕ ФИКСАЦИИ (09-03): поле стои́т на голове, шаг мира делается прямым
        #   взглядом раз на кадр, и «мир остался предсказуем» спрашивается у него — у фиксации
        #   тонкое необъяснено по построению, и её неожиданность ≈ 1 у всех троих (мерено 09-02).
        w = res.get("world") or {}
        if w:
            rec["surprise"].append(float(w["surprise"]))
            rec["explained"].append(float(w["explained"]))
            if w.get("act_residual") is not None:
                rec["act_res"].append(float(w["act_residual"]))
            rec["thick"] += 1
        return res
    rt.feed_visual_field = feed_visual_field

    _fvfr = rt.feed_video_frame

    def feed_video_frame(*a, **kw):
        tr = _fvfr(*a, **kw)
        if rec["t0"] is None:
            rec["t0"] = time.time()
        rec["ticks"] += 1
        rec["hits"] += int(bool(kw.get("crashed")))
        law = kw.get("depth_law") or {}
        rec["g_lon"].append(abs(float(law.get("g_lon", 0.0))))
        rec["g_lat"].append(abs(float(law.get("g_lat", 0.0))))
        rec["yaw"].append(abs(float(law.get("yaw_rate", 0.0))))
        vs = getattr(rt, "_video_stream", None)
        rec["pace"].append(float(getattr(getattr(vs, "body", None), "pace", 0.0) or 0.0))
        if condition == "standing":                       # зажим ЗАМЕРА: тело стоит, глаз живёт
            tr = dict(tr or {})
            tr["motor"] = {"steer": 0.0, "throttle": -1.0}
        return tr
    rt.feed_video_frame = feed_video_frame

    run = FreeRun(rt, frame_dt=0.18, thin_dt=0.06, eyes=True,
                  world_kw={"engine": "carla10", "carla_port": PORT, "spawn": None},
                  fps=20.0, render_scale=2)
    rt._drive_run = run
    run.start()
    t0 = time.time()
    while time.time() - t0 < 90 and not (run.running and int(getattr(run, "frames", 0)) > 3):
        if run.error:
            break
        time.sleep(0.5)
    if run.error:
        run.stop()
        raise RuntimeError(f"[{condition}] мир не поднялся: {run.error}")
    t1 = time.time()
    while time.time() - t1 < SECONDS and run.running:
        time.sleep(0.5)
    run.stop()
    wall = max(1e-6, (time.time() - rec["t0"]) if rec["t0"] else 1e-6)
    return {"condition": condition, "thick": rec["thick"], "ticks": rec["ticks"],
            "surprise": float(np.mean(rec["surprise"])) if rec["surprise"] else float("nan"),
            "explained": float(np.mean(rec["explained"])) if rec["explained"] else float("nan"),
            "act_res_deg": float(np.degrees(np.mean(rec["act_res"]))) if rec["act_res"] else float("nan"),
            "pace": float(np.mean(rec["pace"])) if rec["pace"] else float("nan"),
            "g_lon": float(np.mean(rec["g_lon"])) if rec["g_lon"] else float("nan"),
            "g_lat": float(np.mean(rec["g_lat"])) if rec["g_lat"] else float("nan"),
            "yaw": float(np.mean(rec["yaw"])) if rec["yaw"] else float("nan"),
            "hits_per_min": 60.0 * rec["hits"] / wall, "wall_s": wall}


def main():
    conds = [ONLY] if ONLY else ["autopilot", "substrate", "standing"]
    rows = []
    for c in conds:
        print(f"… {c}: {SECONDS:.0f} с живой CARLA", flush=True)
        rows.append(live(c))
    print("=" * 96)
    print("СУДЬЯ = ПРОЖИТОЕ — три способа прожить один и тот же мир")
    print(f"{'условие':<11}{'толстых':>8}{'неожид.':>9}{'объясн.':>9}{'невязка°':>10}{'темп':>7}"
          f"{'|g_lon|':>9}{'|g_lat|':>9}{'|yaw|':>8}{'удары/мин':>11}")
    for r in rows:
        print(f"{r['condition']:<11}{r['thick']:>8}{r['surprise']:>9.4f}{r['explained']:>9.4f}"
              f"{r['act_res_deg']:>10.3f}{r['pace']:>7.3f}{r['g_lon']:>9.3f}{r['g_lat']:>9.3f}"
              f"{r['yaw']:>8.3f}{r['hits_per_min']:>11.2f}")
    by = {r["condition"]: r for r in rows}
    if {"autopilot", "substrate"} <= by.keys():
        a, s = by["autopilot"], by["substrate"]
        ok = a["surprise"] < s["surprise"] and a["pace"] >= 0.8 * s["pace"]
        print(f"⇒ автопилот против субстрата: неожиданность {a['surprise']:.4f} против {s['surprise']:.4f}, "
              f"темп {a['pace']:.3f} против {s['pace']:.3f} — "
              f"{'СУДЬЯ РАЗЛИЧАЕТ' if ok else '⊗ судья не различает прожитое'}")
    if "standing" in by:
        st = by["standing"]
        print(f"⇒ тёмная комната: неожиданность {st['surprise']:.4f} при темпе {st['pace']:.3f} — "
              f"одной неожиданностью судить нельзя, судья есть ПАРА")
    print("=" * 96)


if __name__ == "__main__":
    main()
