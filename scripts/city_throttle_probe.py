"""city_throttle_probe — ЧТО связывает педаль в городе.

Школа: в городе газ падает с 44% на первом круге до 1-2% со второго, скорость залипает на 0.551,
круг 36 с вместо 22 — и аварий от этого БОЛЬШЕ (3 → 36), то есть ползание не защищает. Реверс тут
ни при чём (он входит при |speed| < 0.12), и поле на 90° не давится (v_open на углах ВЫШЕ).

У педали четыре звена, и связывать может любое:

    _motor_throttle   привычка (OU-дрожь) ⊕ политика с весом conf = 0.6
          ↓
    cap = 2·v_open − 1              лицензия среды
          ↓
    max(throttle, _pace_floor)      храповик, растущий когда поле разрешает прибавить
          ↓
    throttle

Проба печатает все четыре по кругам и показывает, КАКОЕ из них равно итогу — то и держит. Плюс
доля кадров, где каждое звено оказалось связывающим.

⚠ Метрика, несущая утверждение, тут не «медленно», а «кто именно не пускает»: если итог всё время
равен `_motor_throttle`, поле ни при чём и виновата выученная привычка; если равен капу — среда
честно закрыта; если равен храповику — педаль держит собственная инерция разрешений.

⊙⊙ ВТОРОЙ ВОПРОС — куда тянет ПОЛИТИКА внутри первого звена. Вспоминание складывает
`pull_t += sim·rpe · command`, `wsum += |sim·rpe|`, то есть плохо кончившаяся команда входит
СО ЗНАКОМ МИНУС: «ехал на +0.8 и разбился» тянет цель к −0.8, в пол тормоза. Если прожитое в
городе почти сплошь плохое, цель политики уезжает в минус СИСТЕМАТИЧЕСКИ — и тогда клинч не в
поле и не в храповике, а в знаке этой суммы. Печатаю рядом: цель `pull_t/wsum` · что реально
делали вспомненные команды (отдельно с хорошим и с плохим исходом) · каковы исходы.
⚠ Что метрика НАКАЗЫВАЕТ: если цель политики держится около команд с ХОРОШИМ исходом — гипотеза
мертва, знак ни при чём. Контроль — тот же прогон на кольце (CT_CITY=0), где прожитое лучше.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/city_throttle_probe.py [кадров]
     CT_CITY=0 — кольцо (контроль) · CT_SEED — сид
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
SEED = int(os.environ.get("CT_SEED", 2))
CITY = os.environ.get("CT_CITY", "1") == "1"
ABLATE = os.environ.get("CT_ABLATE", "0") == "1"      # педаль без памяти команд вовсе
_CRASH_KINDS = {1: "съезд", 2: "красный", 4: "встречка", 8: "поперечная", 16: "пешеход", 32: "стена"}
from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py

_NAN = float("nan")
_pol = {}                            # последняя вспомненная окрестность, как её видит `_motor_emit`


def instrument():
    """Перехват вспоминания: пересчитываю ТУ ЖЕ сумму, что складывает педаль, и держу её разбор."""
    from core.action_log import ActionLog
    orig = ActionLog.query_similar

    def query_similar(self, probe, *a, **k):
        out = list(orig(self, probe, *a, **k))
        if k.get("action") == "drive" and ABLATE:
            # АБЛЯЦИЯ ЧЕРЕЗ ВХОД, а не через флаг в субстрате: педали нечего вспоминать, поэтому
            # `_pull_base_t` остаётся None и память с педали уходит целиком — вместе с conf и наклоном.
            # Остаются поле (кап), храповик и OU-проба. Это и есть вопрос «нужен ли этот тракт».
            return []
        if k.get("action") == "drive":
            pull_t = wsum = 0.0
            cmds, rpes = [], []
            for _i, sim, e in out:
                if getattr(e, "outcome_rpe", None) is None or len(getattr(e, "command", ())) < 2:
                    continue
                w = float(sim) * float(e.outcome_rpe)
                pull_t += w * float(e.command[1]); wsum += abs(w)
                cmds.append(float(e.command[1])); rpes.append(float(e.outcome_rpe))
            c = np.array(cmds, dtype=float); r = np.array(rpes, dtype=float)
            good = c[r > 0]; bad = c[r < 0]
            _pol.update(
                # ЗЕРКАЛО — цель по старой формуле Σ(sim·rpe·cmd)/Σ|sim·rpe|; оставлено рядом,
                # чтобы в одном прогоне было видно, куда тянуло бы до правки
                mirror=(pull_t / wsum if wsum > 1e-6 else _NAN),
                wsum=wsum, n=len(cmds),
                cmd=(c.mean() if len(c) else _NAN),                # что реально делали
                cmd_good=(good.mean() if len(good) else _NAN),     # …из этого сработавшее
                cmd_bad=(bad.mean() if len(bad) else _NAN),
                rpe=(r.mean() if len(r) else _NAN),
                neg=(float((r < 0).mean()) if len(r) else _NAN))
        return out
    ActionLog.query_similar = query_similar


def main():
    import inspect

    instrument()

    from api.runtime import Runtime
    from process.drive_world import DriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = DriveWorld(w=256, h=144, lights=[], city=CITY, seed=SEED)
    rows = []
    steer = throttle = 0.0
    from collections import Counter
    hits = Counter()                                 # ⚠ метрика ИСХОДА: без неё «тише» = «встал»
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
        # ⚠ `or 1.0` тут был ВТОРЫМ БАГОМ ПРОБЫ: закрытое поле (v_open = 0.0) читалось как
        # ПОЛНОСТЬЮ открытое, и застрявшая машина выглядела как «поле разрешает, а память не пускает»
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
                     float(getattr(_vs, "_gflow_peak", 1.0) or 1.0),
                     float(getattr(fld, "_sf", None) or 1.0) if fld is not None else 1.0,
                     # разбор ПОЛИТИКИ внутри первого звена: ЦЕЛЬ, как её ставит педаль сейчас,
                     # и рядом ЗЕРКАЛО — куда тянула бы старая сумма со знаком исхода
                     # (⚠ `or _NAN` тут был БАГОМ ПРОБЫ: ровный 0.0 falsy и читался как «цели нет»)
                     (_base if (_base := getattr(rt, "_pull_base_t", None)) is not None else _NAN),
                     _pol.get("mirror", _NAN), _pol.get("cmd_good", _NAN),
                     _pol.get("cmd_bad", _NAN), _pol.get("rpe", _NAN), _pol.get("neg", _NAN),
                     _pol.get("wsum", _NAN), float(_pol.get("n", 0)),
                     float(getattr(rt, "_pull_step_t", 0.0) or 0.0)))

    a = np.array(rows, dtype=float)
    lap, habit, cap, pf, thr, spd, vo, gsm, gpk, sf = (a[:, i] for i in range(10))
    tgt, mirror, cgood, cbad, rpe, neg, wsum, nnb, step = (a[:, i] for i in range(10, 19))
    print(f"кадров {len(a)} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED}"
          f" · педаль: {'БЕЗ ПАМЯТИ (абляция)' if ABLATE else 'память команд'}\n")
    print(f"  ИСХОД: кругов {lap.max() + 1:.0f} · аварий {hits['всего']} "
          f"({' · '.join(f'{k} {v}' for k, v in hits.most_common() if k != 'всего') or '—'}) · "
          f"скорость {spd.mean():.3f} · доля газа {(thr > 0).mean():.0%}\n")
    print(f"{'круг':>5}{'кадров':>8}{'привычка':>10}{'кап':>8}{'храповик':>10}{'ИТОГ':>8}"
          f"{'v_open':>8}{'скорость':>10}{'поток':>8}{'ПИК':>8}{'sf':>7}{'порог роста':>13}")
    for L in sorted(set(lap.tolist())):
        s = lap == L
        if s.sum() < 30:
            continue
        print(f"{int(L):>5}{int(s.sum()):>8}"
              f"{habit[s].mean():>10.3f}{cap[s].mean():>8.3f}{pf[s].mean():>10.3f}"
              f"{thr[s].mean():>8.3f}{vo[s].mean():>8.3f}{spd[s].mean():>10.3f}"
              f"{gsm[s].mean():>8.2f}{gpk[s].mean():>8.2f}{sf[s].mean():>7.3f}"
              f"{sf[s].mean() * 1.05:>13.3f}")

    # КТО СВЯЗЫВАЕТ: итог совпадает с чьим значением (в пределах кванта дрожи)
    tol = 0.02
    b_habit = np.abs(thr - habit) <= tol
    b_cap = (np.abs(thr - cap) <= tol) & ~b_habit
    b_pf = (np.abs(thr - pf) <= tol) & ~b_habit & ~b_cap
    # ⊙ Храповик асимметричен: растёт на 0.08·_rel за тик (на тонком ≈ +0.027), а в ветке «иначе»
    # становится min(_pf, max(0, cap)) — то есть ОДИН кадр с cap ≤ 0 (v_open ≤ 0.5) сбрасывает его
    # в ноль. Средние это прячут, поэтому считаю ПРОВАЛЫ.
    zero_hit = vo <= 0.5                       # кадр, обнуляющий пол
    climb = vo > sf * 1.05                     # кадр, в котором пол растёт
    runs, cur = [], 0
    for z in zero_hit:
        if z:
            runs.append(cur); cur = 0
        else:
            cur += 1
    runs.append(cur)
    runs = np.array(runs, dtype=float)
    print(f"\n  ХРАПОВИК: кадров-обнулителей (v_open ≤ 0.5) {zero_hit.mean():>5.1%} · "
          f"кадров роста {climb.mean():>5.1%}")
    print(f"    между обнулениями в среднем {runs.mean():.0f} кадров, медиана {np.median(runs):.0f} — "
          f"за них пол успевает подняться до ~{min(1.0, 0.027 * np.median(runs)):.2f}")
    print(f"\n  СВЯЗЫВАЕТ (итог совпал с этим звеном, ±{tol}):")
    print(f"    привычка+политика {b_habit.mean():>6.0%}  ·  кап поля {b_cap.mean():>6.0%}  ·  "
          f"храповик {b_pf.mean():>6.0%}  ·  ничьё {1 - (b_habit | b_cap | b_pf).mean():>6.0%}")
    print(f"  средние: привычка {habit.mean():+.3f} · кап {cap.mean():+.3f} · "
          f"храповик {pf.mean():+.3f} · итог {thr.mean():+.3f}")

    # ⊙⊙ КУДА ТЯНЕТ ВСПОМНЕННОЕ — разбор ПЕРВОГО звена. Цель политики против того, что в той же
    # окрестности реально СРАБАТЫВАЛО: если цель уезжает ниже хороших команд, педаль давит знак.
    ok = ~np.isnan(tgt)
    print(f"\n  ПОЛИТИКА (окрестность с исходом есть на {ok.mean():>4.0%} кадров, "
          f"соседей медиана {np.nanmedian(nnb):.0f} из 8)")
    print(f"{'круг':>5}{'ЦЕЛЬ':>8}{'шаг':>8}{'ЗЕРКАЛО':>10}{'…хорошие':>10}{'…плохие':>10}"
          f"{'исход':>8}{'доля<0':>8}{'привычка':>10}")
    for L in sorted(set(lap.tolist())):
        s = (lap == L) & ok
        if s.sum() < 30:
            continue
        print(f"{int(L):>5}{np.nanmean(tgt[s]):>+8.3f}{np.nanmean(step[s]):>+8.3f}"
              f"{np.nanmean(mirror[s]):>+10.3f}{np.nanmean(cgood[s]):>+10.3f}"
              f"{np.nanmean(cbad[s]):>+10.3f}{np.nanmean(rpe[s]):>+8.3f}"
              f"{np.nanmean(neg[s]):>8.0%}{habit[s].mean():>+10.3f}")
    if ok.any():
        _t, _g, _m = np.nanmean(tgt[ok]), np.nanmean(cgood[ok]), np.nanmean(mirror[ok])
        print(f"\n  цель {_t:+.3f} против сработавших команд {_g:+.3f}"
              f" (зеркало старой формулы дало бы {_m:+.3f}) · итоговый газ {thr.mean():+.3f}")
        print("  ⚠ цель ОБЯЗАНА лежать внутри прожитого — если она вне [мин, макс] команд, "
              "вспоминание не интерполирует, а отражает")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
