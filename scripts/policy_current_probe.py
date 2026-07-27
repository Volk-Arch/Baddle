"""policy_current_probe — течёт ли ток по проводу «прожитое → руль».

Учиться ездить субстрат может ровно одним трактом (`_motor_emit`): прожитые акты вождения
вспоминаются по 6-мерной пробе, и их команды тянут руль с весом

    conf = min(0.6, wsum),   wsum = Σ |сходство × outcome_rpe|

Если `wsum ≈ 0` — политика не влияет НИ НА ЧТО, и кривая обучения будет плоской на любом коммите,
сколько кругов ни наматывай. Это надо померить ПРЕЖДЕ, чем искать регресс во взгляде: иначе
можно долго сравнивать срезы кода там, где провод и так обесточен.

Меряю за длинный заезд:
  · сколько актов вождения ЛОЖИТСЯ в лог и у скольких есть ОЦЕНЁННЫЙ исход (`outcome_rpe`);
  · как часто `query_similar` вообще что-то возвращает, и сколько из возвращённого — с исходом;
  · доля кадров, где нашлась окрестность (`_motor_expected_rpe` не None) — то есть предсказание есть;
  · и РАСПРЕДЕЛЕНИЕ conf по кадрам: где сидит вес, с которым выученное входит в руль.

⚠ Вопрос, который метрика НАКАЗЫВАЕТ: conf ≈ 0 значит «руль = взгляд + шум», и никакие круги
этого не изменят.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == "scripts" else r"C:\git\Baddle"
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("PC_FRAMES", 2400))       # ~144 сим-с ≈ 6 кругов
SEED = int(os.environ.get("PC_SEED", 0))

stats = {"queries": 0, "returned": 0, "with_rpe": 0, "wsum": [], "sim": []}


def instrument():
    from core.action_log import ActionLog
    orig = ActionLog.query_similar

    def query_similar(self, probe, *a, **k):
        out = list(orig(self, probe, *a, **k))
        if k.get("action") == "drive" or (a and a[-1] == "drive"):
            stats["queries"] += 1
            stats["returned"] += len(out)
            ws = 0.0
            for _i, sim, e in out:
                stats["sim"].append(float(sim))
                if getattr(e, "outcome_rpe", None) is not None and len(getattr(e, "command", ())) >= 2:
                    stats["with_rpe"] += 1
                    ws += abs(float(sim) * float(e.outcome_rpe))
            stats["wsum"].append(ws)
        return out
    ActionLog.query_similar = query_similar


def main():
    instrument()
    from api.runtime import Runtime
    from process.drive_world import DriveWorld

    rt = Runtime(auto_load=False)
    world = DriveWorld(w=256, h=144, lights=[], seed=SEED)
    steer = throttle = 0.0
    have_pred = 0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        tr = rt.feed_video_frame(frame, depth=world.depth, semantic=world.semantic,
                                 nav=world.nav_hint(), depth_law=world.depth_law(),
                                 crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
                                 g_lat=world.g_lat, g_lon=world.g_lon,
                                 skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        if getattr(rt, "_motor_expected_rpe", None) is not None:
            have_pred += 1

    log = rt.action_log
    entries = list(getattr(log, "_entries", []))
    drives = [e for e in entries if getattr(e, "action", None) == "drive"
              or "drive" in str(getattr(e, "kind", ""))]
    rated = [e for e in entries if getattr(e, "outcome_rpe", None) is not None]
    ws = np.array(stats["wsum"], dtype=float) if stats["wsum"] else np.zeros(1)
    conf = np.minimum(0.6, ws)

    print(f"кадров {FRAMES} · сид {SEED} · кругов ≈ {FRAMES * 0.06 / 22:.1f}\n")
    print(f"  лог актов:        всего {len(entries)} · «drive» {len(drives)} · "
          f"С ОЦЕНЁННЫМ исходом {len(rated)} ({len(rated) / max(1, len(entries)):.0%})")
    print(f"  запросов к опыту: {stats['queries']} · вернулось записей {stats['returned']} "
          f"(в среднем {stats['returned'] / max(1, stats['queries']):.1f} на запрос)")
    print(f"  из них годных:    {stats['with_rpe']} "
          f"({stats['with_rpe'] / max(1, stats['returned']):.0%} — у остальных нет исхода)")
    print(f"  предсказание есть: {have_pred / FRAMES:.0%} кадров")
    print(f"\n  ВЕС ВЫУЧЕННОГО В РУЛЕ (conf): медиана {np.median(conf):.3f} · "
          f"90-й {np.percentile(conf, 90):.3f} · макс {conf.max():.3f}")
    print(f"  доля кадров, где выученное вообще влияет (conf > 0.01): {(conf > 0.01).mean():.0%}")
    print(f"  доля, где оно ДОМИНИРУЕТ над взглядом (conf > 0.3):      {(conf > 0.3).mean():.0%}")

    # ⊙⊙ НАСКОЛЬКО потолок «перекрыт»: conf = min(0.6, wsum), и если wsum ходит кратно выше 0.6,
    # то никакая перестройка опыта не сдвинет вес — величина потеряна ещё до применения.
    print(f"\n  сырая сумма wsum (до потолка 0.6): медиана {np.median(ws):.2f} · "
          f"10-й {np.percentile(ws, 10):.2f} · макс {ws.max():.2f} · "
          f"ниже потолка {100 * (ws < 0.6).mean():.1f}% запросов")
    sim = np.array(stats["sim"], dtype=float) if stats["sim"] else np.zeros(1)
    print(f"  сходство вспомненного: медиана {np.median(sim):.3f} · "
          f"10-й {np.percentile(sim, 10):.3f} · мин {sim.min():.3f}")
    # …и РАСТЁТ ли что-нибудь с опытом: первая сотня запросов против последней
    if len(ws) >= 200:
        print(f"  первые 100 запросов: wsum {ws[:100].mean():.2f} · "
              f"последние 100: {ws[-100:].mean():.2f}  "
              f"(conf {min(0.6, ws[:100].mean()):.2f} → {min(0.6, ws[-100:].mean()):.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
