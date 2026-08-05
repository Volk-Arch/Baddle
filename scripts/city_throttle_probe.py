"""city_throttle_probe — ЧТО связывает педаль, и чем это кончается.

У педали три звена, и связывать может любое:

    _motor_throttle   привычка (OU-проба вокруг прошлой команды)
          ↓
    max(throttle, вигор)            «насколько тут вообще получается» — доля окупившихся актов
          ↓
    min(throttle, 2·v_open − 1)     лицензия среды, когда поле не пускает
          ↓
    throttle

Проба печатает все три по кругам и показывает, КАКОЕ равно итогу — то и держит.

⚠ Метрика, несущая утверждение, тут не «медленно», а «кто именно не пускает»: если итог всё время
равен привычке, ни поле, ни вигор ни при чём; если равен вигору — темп задаёт то, как здесь
платят; если капу — среда честно закрыта.
⚠ И рядом ВСЕГДА исход (аварии по видам ⊕ скорость): «стало тише» и «перестал ехать» — разные
утверждения, и без аварий они неотличимы.
⊗ Ветки «политика на педали» тут больше нет: вспоминание команд по 8 соседям снято 07-28 (цель
была ЗЕРКАЛОМ прожитого, `conf` — константой над формулой, предсказание исхода не предсказывало).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/city_throttle_probe.py [кадров]
     CT_CITY=0 — кольцо · CT_SEED — сид
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
SEED = int(os.environ.get("CT_SEED", 2))
CITY = os.environ.get("CT_CITY", "1") == "1"
_CRASH_KINDS = {1: "съезд", 2: "красный", 4: "встречка", 8: "поперечная", 16: "пешеход", 32: "стена"}

from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def main():
    import inspect
    from collections import Counter

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=SEED)
    rows, hits = [], Counter()
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        if crashed:
            hits["всего"] += 1
            for _bit, _nm in _CRASH_KINDS.items():
                if int(kinds or 0) & _bit:
                    hits[_nm] += 1
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        # ⚠ `or 1.0` тут был БАГОМ: закрытое поле (v_open = 0.0) читалось как полностью открытое,
        # и застрявшая машина выглядела как «поле разрешает, а память не пускает»
        vo = float(getattr(fld, "v_open", None) or 0.0) if fld is not None else 1.0
        if fld is not None and getattr(fld, "v_open", None) is None:
            vo = 1.0                                 # поля ещё нет — не наговаривать на него закрытость
        _vs = getattr(rt, "_video_stream", None)
        rows.append((float(world.lap), float(getattr(rt, "_motor_throttle", 0.0)),
                     2.0 * vo - 1.0, float(getattr(rt, "_pace_floor", 0.0)),
                     throttle, float(world.speed), vo,
                     # ЧУВСТВО ТЕМПА и его эталон: `spd` = gflow/peak, а peak затухает 0.98/тик,
                     # значит после долгого ползания эталон опускается до ползания и spd → 1.0
                     float(getattr(_vs, "_gflow_sm", 0.0) or 0.0),
                     # ⊗ `_gflow_peak` СНЯТ 08-05 вместе с нормировкой на свой пик — она делала темп
                     # «долей моего максимума» вместо доли проектной скорости. Здесь теперь сам темп,
                     # абсолютный (высоты глаза/с ÷ проектная). ⚠ Читать его через getattr с
                     # умолчанием было бы той же ловушкой: пик исчез, а 1.0 возвращался бы молча.
                     float(getattr(_vs, "_pace_abs", 0.0) or 0.0),
                     float(getattr(fld, "_sf", None) or 1.0) if fld is not None else 1.0))

    a = np.array(rows, dtype=float)
    lap, habit, cap, vig, thr, spd, vo, gsm, gpk, sf = (a[:, i] for i in range(10))
    print(f"кадров {len(a)} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED}\n")
    print(f"  ИСХОД: кругов {lap.max() + 1:.0f} · аварий {hits['всего']} "
          f"({' · '.join(f'{k} {v}' for k, v in hits.most_common() if k != 'всего') or '—'}) · "
          f"скорость {spd.mean():.3f} · доля газа {(thr > 0).mean():.0%}\n")
    print(f"{'круг':>5}{'кадров':>8}{'привычка':>10}{'кап':>8}{'ВИГОР':>8}{'ИТОГ':>8}"
          f"{'v_open':>8}{'скорость':>10}{'поток':>8}{'ПИК':>8}{'sf':>7}")
    for L in sorted(set(lap.tolist())):
        s = lap == L
        if s.sum() < 30:
            continue
        print(f"{int(L):>5}{int(s.sum()):>8}{habit[s].mean():>10.3f}{cap[s].mean():>8.3f}"
              f"{vig[s].mean():>8.3f}{thr[s].mean():>8.3f}{vo[s].mean():>8.3f}"
              f"{spd[s].mean():>10.3f}{gsm[s].mean():>8.2f}{gpk[s].mean():>8.2f}{sf[s].mean():>7.3f}")

    tol = 0.02
    b_habit = np.abs(thr - habit) <= tol
    b_cap = (np.abs(thr - cap) <= tol) & ~b_habit
    b_vig = (np.abs(thr - vig) <= tol) & ~b_habit & ~b_cap
    print(f"\n  СВЯЗЫВАЕТ (итог совпал с этим звеном, ±{tol}):")
    print(f"    привычка {b_habit.mean():>6.0%}  ·  кап поля {b_cap.mean():>6.0%}  ·  "
          f"вигор {b_vig.mean():>6.0%}  ·  ничьё {1 - (b_habit | b_cap | b_vig).mean():>6.0%}")
    print(f"  средние: привычка {habit.mean():+.3f} · кап {cap.mean():+.3f} · "
          f"вигор {vig.mean():+.3f} · итог {thr.mean():+.3f}")
    # ⊙ МОДЕЛЬ ТЕЛА — чем она себя нащупала и что из этого пошло в упреждение руля
    print(f"\n  ТЕЛО (модель нащупана по ЗРИТЕЛЬНОМУ дрейфу): "
          f"lag {float(getattr(rt, '_lag_mean', 0.0)):.3f} с "
          f"(n={int(getattr(rt, '_lag_n', 0))}) · gain {float(getattr(rt, '_gain_mean', 0.0)):+.3f} "
          f"(n={int(getattr(rt, '_gain_n', 0))}) · τ_act {float(getattr(rt, '_tau_act', 0.0)):.3f} с "
          f"— это и есть, НА СКОЛЬКО вперёд руль читает поле")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
