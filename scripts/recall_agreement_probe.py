"""recall_agreement_probe — является ли СОГЛАСИЕ вспомненного честной мерой «насколько я это знаю».

Вес выученного (`conf`) сейчас константа: `min(0.6, wsum)` при wsum ≈ 6.5. Заменить её на точность
собственного предсказания НЕЛЬЗЯ — мерено, предсказание не предсказывает (corr −0.011 с прожитым,
беду от не-беды не отличает). Остаётся кандидат, который ничего нового не вводит: **согласие**
вспомненных соседей. Сходятся их исходы — привычке можно верить; разбегаются — ведёт поле.

Но у согласия та же ловушка, что у точности, и её надо снять ДО правки. Меряю две вещи:

  1. ВАРЬИРУЕТСЯ ли согласие вообще — или оно, как `conf`, всюду одинаково;
  2. НЕСЁТ ли оно утверждение: на согласных окрестностях вспоминание должно ошибаться МЕНЬШЕ.
     Это единственное, что отличает меру знания от украшения. Если ошибка одинакова при согласии
     и при разброде — величина слепа к своему вопросу, и её нельзя ставить весом.

Согласие считается двумя способами, потому что у политики теперь два разных вопроса:
  · по ИСХОДАМ соседей   — «здесь обычно кончается одинаково?»
  · по КОМАНДАМ ГАЗА     — «здесь все жали одинаково?» (руль полевой, педаль осталась политике)

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/recall_agreement_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
SEED = int(os.environ.get("RA_SEED", 0))
last: dict = {}


def instrument():
    from core.action_log import ActionLog
    orig = ActionLog.query_similar

    def query_similar(self, probe, *a, **k):
        out = list(orig(self, probe, *a, **k))
        if k.get("action") == "drive":
            nb = [(float(s), float(e.outcome_rpe), float(e.command[1]))
                  for _i, s, e in out
                  if getattr(e, "outcome_rpe", None) is not None and len(getattr(e, "command", ())) > 1]
            last["nb"] = nb
        return out
    ActionLog.query_similar = query_similar


def wstats(w, v):
    """Взвешенные среднее и разброс — тем же весом (сходство), которым тянется сама политика."""
    w = np.asarray(w, dtype=float); v = np.asarray(v, dtype=float)
    if w.sum() <= 0:
        return float("nan"), float("nan")
    m = float((w * v).sum() / w.sum())
    sd = float(np.sqrt(max(0.0, (w * (v - m) ** 2).sum() / w.sum())))
    return m, sd


def main():
    instrument()
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(w=256, h=144, lights=[], seed=SEED)
    rows, seen = [], set()
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        ent = getattr(rt, "_pending_motor_entry", None)
        nb = last.get("nb")
        if ent is not None and nb and len(nb) >= 4 and id(ent) not in seen:
            seen.add(id(ent))
            w = [n[0] for n in nb]
            mr, sr = wstats(w, [n[1] for n in nb])          # исходы соседей
            mt, st = wstats(w, [n[2] for n in nb])          # их команды газа
            rows.append((mr, sr, mt, st, ent))

    got = [(r[0], r[1], r[2], r[3], float(r[4].outcome_rpe))
           for r in rows if getattr(r[4], "outcome_rpe", None) is not None]
    if len(got) < 60:
        print(f"пар мало ({len(got)})")
        return 1
    A = np.array([g[:4] + (g[4],) for g in got], dtype=float)
    mr, sr, mt, st, lived = (A[:, i] for i in range(5))
    err = np.abs(mr - lived)                                 # ошибка вспоминания на этом кадре

    def corr(u, v):
        if u.std() < 1e-12 or v.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    print(f"кадров с окрестностью: {len(got)}\n")
    print(f"  разброс ИСХОДОВ соседей: медиана {np.median(sr):.3f} · 10-й {np.percentile(sr, 10):.3f}"
          f" · 90-й {np.percentile(sr, 90):.3f} · размах {sr.min():.3f}…{sr.max():.3f}")
    print(f"  разброс их ГАЗА:         медиана {np.median(st):.3f} · 10-й {np.percentile(st, 10):.3f}"
          f" · 90-й {np.percentile(st, 90):.3f} · размах {st.min():.3f}…{st.max():.3f}")

    lo, hi = sr <= np.percentile(sr, 25), sr >= np.percentile(sr, 75)
    d = err[hi].mean() - err[lo].mean()
    se = np.sqrt(err[hi].var(ddof=1) / hi.sum() + err[lo].var(ddof=1) / lo.sum())
    print(f"\n  НЕСЁТ ЛИ УТВЕРЖДЕНИЕ — ошибка вспоминания:")
    print(f"    где соседи СОГЛАСНЫ  (нижняя четверть разброса): {err[lo].mean():.3f}")
    print(f"    где РАЗБЕГАЮТСЯ      (верхняя четверть):         {err[hi].mean():.3f}")
    print(f"    разница {d:+.3f} ± {2 * se:.3f}  "
          f"{'ЗНАЧИМО — согласие говорит о знании' if d > 2 * se else 'В ШУМЕ — величина слепа'}")
    print(f"    corr(разброс, ошибка) {corr(sr, err):+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
