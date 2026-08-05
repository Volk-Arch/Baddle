"""drive_reference — ЭТАЛОН ВОЖДЕНИЯ, ЗАВЕДЁННЫЙ ЗАНОВО, и диагноз ЗАМКА ВИГОРА одним прогоном.

⚠⚠⚠⚠ ПОВОД. `0.0 съездов · |car_x| 0.271 · скорость 4.264` цитировали ТРИ ДНЯ, и оно не
воспроизводится НИ В ОДНОМ дереве — включая тот коммит, где родилось. Все ездовые сравнения
08-02..04 делались против фантома. Пока эталона нет, ни одна правка физики не судима.

⊙ И второй вопрос лежит в ТОМ ЖЕ прогоне, поэтому прибор один, а не два: если машина не трогается,
эталон записывает не поле, а ЗАМОК. Два сида из трёх стояли при ЗДОРОВОМ поле (v_open 0.482).

## ЧТО ЗДЕСЬ МЕРЯЕТСЯ

  1. ЭТАЛОН — по сидам, парно: скорость · «кадров вне» ⊕ ВХОДОВ (пара обязательна) · |car_x| ·
     аварии по видам · доля кадров, где машина вообще двигалась;
  2. КТО СВЯЗЫВАЕТ педаль — привычка / кап поля / вигор (чей уровень совпал с итогом);
  3. ЗАМОК — распределение ШТАМПОВ окна вигора по ветвям, и ветвь называется ПРЯМО, а не по значению.

## ПЕТЛЯ, КОТОРУЮ СУДИМ (`runtime_sensors`, прочитано в коде)

    pace_floor = доля исходов rpe ≥ 0 по окну (нужно ≥ _VIGOR_MIN=25 наблюдений)
    throttle   = max(throttle, pace_floor)
    исход акта:  авария        → −(0.65 + 0.5·crash_speed)
                 thr > 0.1     →  0.05 + 0.15·pace − 0.15·max(0, thr − pace)
                 иначе         → −0.05

Стоя `pace = 0` ⇒ ветвь газа даёт `0.05 − 0.15·thr`, то есть **газ выше ~0.33 стоя штампуется
ОТРИЦАТЕЛЬНО**. Член недобора строился ловить «мир перестал отвечать» (нос в дерево), а на холодном
старте он записывает СОБСТВЕННУЮ ИНЕРЦИЮ ТЕЛА на счёт мира — смешение владельца величины.

## ПРЕ-РЕГИСТРАЦИЯ — что какой исход будет значить (объявлено ДО прогона)

  · **преобладает ГЛОХНЕТ** (thr ≤ 0.1 на толстых тиках) ⇒ замок в том, что педаль НЕ ЖМЁТСЯ вовсе:
    поднять её нечему, и член недобора ни при чём — гипотеза выше НЕВЕРНА;
  · **преобладает НЕДОБОР** (thr > 0.1, но штамп < 0) ⇒ замок именно в нём: акт совершается и
    наказывается, потому что тело не успело разогнаться. Чинится ЗНАКОМ, а не порогом;
  · **доля ≥0 заметна, а машина стоит** ⇒ держит НЕ вигор (смотреть, кто связывает) — оба диагноза
    неверны, и виноват кап или привычка.
  · Отдельно печатается МЁРТВАЯ ЗОНА: до 25-го наблюдения `pace_floor = 0` ПО ПОСТРОЕНИЮ — это
    ~75 кадров, в которые педаль может поднять только поле или привычка.

## САМОПРОВЕРКА ПРИБОРА (без неё ноль ничего не значит)

Штампы пересчитываются пробой из ТЕХ ЖЕ величин, что берёт субстрат (своя команда ⊕ своё чувство
темпа `_last_speed`), и сверяются с фактическим содержимым `_vigor_hist`. Расхождение печатается:
если пересчёт не сходится с окном, читать ветви НЕЛЬЗЯ — прибор мерит не то, чем живёт орган.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_reference_probe.py
     DR_FRAMES — кадров на сид (700) · DR_SEEDS — сиды (0,1,2) · DR_CITY=0 — кольцо
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("DR_FRAMES", 700))
SEEDS = [int(s) for s in os.environ.get("DR_SEEDS", "0,1,2").split(",")]
CITY = os.environ.get("DR_CITY", "1") == "1"
_CRASH_KINDS = {1: "съезд", 2: "красный", 4: "встречка", 8: "поперечная", 16: "пешеход", 32: "стена"}
_VIGOR_MIN = 25                     # зеркало `runtime_sensors._VIGOR_MIN` — если разойдётся, мёртвая зона соврёт

from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def run_one(seed: int):
    import inspect
    from collections import Counter

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=seed)      # умолчания мира = продакшен
    rows, hits = [], Counter()
    steer = throttle = 0.0
    gate_frame = -1                                              # когда окно набрало _VIGOR_MIN
    # ⊙ ЖУРНАЛА ЕЗДЫ НЕТ: акт пишется с `store=False` (runtime_sensors:3828) и живёт ОДИН тик как
    # `_pending_motor_entry`. Но исход субстрат проставляет ЭТОМУ ЖЕ объекту следующим тиком ⇒
    # достаточно держать ссылку: команда придёт неокруглённой, штамп — настоящим, без моделирования.
    pend, seen = [], set()
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        # ⚠⚠ БИТ 0 — НЕ СОБЫТИЕ, А УРОВЕНЬ: `take_hits` подмешивает `info["out_of_road"]` каждый шаг,
        # поэтому «аварий» по всем битам = доля времени вне дороги под именем счёта (та самая ошибка,
        # ради которой заведена пара «кадров вне ⊕ входов»). УДАР считается только по прочим битам.
        if int(kinds or 0) & ~1:
            hits["ударов"] += 1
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
        thr_prev = throttle
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        _vs = getattr(rt, "_video_stream", None)
        fld = getattr(_vs, "_last_field", None)
        # ⚠ `or 1.0` тут был БАГОМ (city_throttle_probe): закрытое поле читалось как открытое
        vo = float(getattr(fld, "v_open", None) or 0.0) if fld is not None else 1.0
        if fld is not None and getattr(fld, "v_open", None) is None:
            vo = 1.0                                 # поля ещё нет — не наговаривать на него закрытость
        _pe = getattr(rt, "_pending_motor_entry", None)
        if _pe is not None and id(_pe) not in seen:
            seen.add(id(_pe)); pend.append(_pe)
        _vh = getattr(rt, "_vigor_hist", None)
        n_vh = len(_vh) if _vh is not None else 0
        if gate_frame < 0 and n_vh >= _VIGOR_MIN:
            gate_frame = i
        rows.append((float(world.speed), float(world.car_x),
                     1.0 if (int(kinds or 0) & 1) else 0.0,          # УРОВЕНЬ «вне дороги»
                     1.0 if crashed else 0.0, float(cspeed or 0.0),
                     float(getattr(rt, "_motor_throttle", 0.0)),     # привычка
                     2.0 * vo - 1.0,                                 # кап поля
                     float(getattr(rt, "_pace_floor", 0.0)),         # ВИГОР
                     throttle, thr_prev, vo,
                     float(getattr(_vs, "_last_speed", 1.0) or 1.0), # своё чувство темпа (зум)
                     float(n_vh), float(world.lap)))
    stamps = list(getattr(rt, "_vigor_hist", []) or [])
    acts = [(list(e.command), e.outcome_rpe) for e in pend if getattr(e, "command", None)]
    return np.array(rows, dtype=float), hits, stamps, gate_frame, acts


def _branches(acts: list, stamps: list) -> dict:
    """Ветви штампов — ИЗ ЖУРНАЛА АКТОВ, где лежит и команда, и её исход.

    ⊙⊙ Первый заход пересчитывал штамп из `trace["motor"]`, и сверка встала на 95%: **payload
    ОКРУГЛЁН до 3 знаков** (`runtime_sensors:3819`) — это величина ДЛЯ ПОКАЗА, а орган штампует
    свою, неокруглённую. Классическая яма «мерю не ту величину, чем живёт орган», и поймал её
    только поэлементный контроль: по мультимножеству расхождение в 5-м знаке выглядело согласием.
    ⇒ команда берётся из `action_log`, штамп — оттуда же, и моделировать нечего вовсе:
    такт тика, момент обновления `_last_speed` и порядок записи перестают быть допущениями.

    Ветвь читается по КОМАНДЕ (как в коде): авария → газ (thr > 0.1) → глохнет.
    Темп ВОССТАНАВЛИВАЕТСЯ алгеброй из самого штампа — он и говорит, сколько отнял недобор.
    """
    ok_acts = [(float(c[1]), float(r)) for (c, r) in acts if r is not None and len(c) > 1]
    if not ok_acts:
        return {"n": 0, "agree": float("nan")}
    cmd = np.array([c for c, _r in ok_acts], dtype=float)
    rpe = np.array([r for _c, r in ok_acts], dtype=float)
    kind = np.where(rpe < -0.11, 0, np.where(cmd > 0.1, 1, 2))       # 0 авария · 1 газ · 2 глохнет
    # ⊙ САМОПРОВЕРКА: окно вигора наполняется ИЗ ЭТИХ ЖЕ штампов ⇒ хвосты обязаны совпасть точно
    real = np.array(stamps, dtype=float)
    k = min(len(real), len(rpe))
    agree = float(np.mean(np.abs(real[-k:] - rpe[-k:]) < 1e-9)) if k > 0 else float("nan")
    # ТЕМП, восстановленный из штампа газовой ветви: rpe = 0.05 + 0.15·pace − 0.15·max(0, thr−pace)
    g = kind == 1
    pace = np.full(len(rpe), np.nan)
    if g.any():
        p_short = (rpe[g] - 0.05 + 0.15 * cmd[g]) / 0.3      # случай thr > pace (есть недобор)
        p_full = (rpe[g] - 0.05) / 0.15                      # случай thr ≤ pace (недобора нет)
        pace[g] = np.where(p_short < cmd[g], p_short, p_full)
    short = np.where(g, 0.15 * np.maximum(0.0, cmd - pace), 0.0)     # СКОЛЬКО отнял недобор
    return {"n": len(rpe), "cmd": cmd, "rpe": rpe, "kind": kind, "pace": pace, "short": short,
            "agree": agree, "k": k}


def main():
    print(f"ЭТАЛОН ВОЖДЕНИЯ · {'ГОРОД' if CITY else 'кольцо'} · {FRAMES} кадров на сид · "
          f"сиды {SEEDS}\n")
    print(f"{'сид':>4}{'скорость':>10}{'ехала':>8}{'кадров вне':>12}{'входов':>8}{'|car_x|':>9}"
          f"{'ударов':>8}{'кругов':>8}{'ВИГОР':>8}{'v_open':>8}{'газ':>7}")
    acc, all_hits, diag = [], [], []
    from collections import Counter
    tot = Counter()
    for s in SEEDS:
        a, hits, stamps, gate, acts = run_one(s)
        spd, carx, off, crash, cspd, habit, cap, vig, thr, thr_prev, vo, zoom, nvh, lap = (
            a[:, i] for i in range(14))
        enters = float(off[0] + np.sum((off[1:] > 0.5) & (off[:-1] < 0.5)))
        row = (float(spd.mean()), float((spd > 0.05).mean()), float(off.sum()), enters,
               float(np.abs(carx).mean()), float(hits["ударов"]), float(lap.max() + 1),
               float(vig.mean()), float(vo.mean()), float((thr > 0).mean()))
        acc.append(row)
        for k, v in hits.items():
            tot[k] += v
        print(f"{s:>4}{row[0]:>10.3f}{row[1]:>8.0%}{int(row[2]):>12}{int(row[3]):>8}"
              f"{row[4]:>9.3f}{int(row[5]):>8}{int(row[6]):>8}{row[7]:>8.3f}{row[8]:>8.3f}"
              f"{row[9]:>7.0%}", flush=True)
        diag.append((s, a, stamps, gate, acts))
    arr = np.array(acc, dtype=float)
    m = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1) if len(acc) > 1 else np.zeros(10)
    print(f"{'сред':>4}{m[0]:>10.3f}{m[1]:>8.0%}{m[2]:>12.1f}{m[3]:>8.1f}{m[4]:>9.3f}"
          f"{m[5]:>8.1f}{m[6]:>8.1f}{m[7]:>8.3f}{m[8]:>8.3f}{m[9]:>7.0%}")
    print(f"{'σ':>4}{sd[0]:>10.3f}{'':>8}{sd[2]:>12.1f}{sd[3]:>8.1f}{sd[4]:>9.3f}{sd[5]:>8.1f}")
    print(f"\n  ⊙ ЭТАЛОН: вне дороги {100 * m[2] / FRAMES:.1f}% времени · входов {m[3]:.1f} · "
          f"скорость {m[0]:.3f} · |car_x| {m[4]:.3f} · ударов {m[5]:.1f}")
    print(f"  по видам: {' · '.join(f'{k} {v}' for k, v in tot.most_common() if k != 'ударов') or '—'}"
          f"   ⚠ «съезд» здесь — КАДРЫ (уровень), прочие — события")
    print("  ⚠ пара «кадров вне ⊕ входов» обязательна: один вход при огромной доле = уехал насовсем")

    # ── ЗАМОК ──────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("ЗАМОК ВИГОРА — ветви штампов (пересчёт из своей команды ⊕ своего чувства темпа)\n")
    print(f"{'сид':>4}{'штампов':>9}{'авария':>9}{'ГАЗ':>7}{'глохнет':>9}"
          f"{'из газа <0':>12}{'доля ≥0':>9}{'сверка':>9}{'ср.газ':>8}{'ср.темп':>9}"
          f"{'НЕДОБОР':>9}{'мёртвая':>9}")
    for s, a, stamps, gate, acts in diag:
        b = _branches(acts, stamps)
        if not b.get("n"):
            print(f"{s:>4}{'актов со штампом нет':>50}")
            continue
        kind, rpe, cmd, pace, short = b["kind"], b["rpe"], b["cmd"], b["pace"], b["short"]
        g = kind == 1
        neg_gas = float((rpe[g] < 0).mean()) if g.any() else float("nan")
        print(f"{s:>4}{b['n']:>9}{(kind == 0).mean():>9.0%}{g.mean():>7.0%}"
              f"{(kind == 2).mean():>9.0%}{neg_gas:>12.0%}{(rpe >= 0).mean():>9.0%}"
              f"{b['agree']:>9.0%}{(cmd[g].mean() if g.any() else np.nan):>8.3f}"
              f"{(np.nanmean(pace[g]) if g.any() else np.nan):>9.3f}"
              f"{(short[g].mean() if g.any() else np.nan):>9.3f}"
              f"{(gate if gate >= 0 else -1):>9}")
    print("\n  ⚠ сверка < 100% ⇒ журнал и окно разошлись, и ВЕТВИ ЧИТАТЬ НЕЛЬЗЯ")
    print("  · «из газа <0» = акт совершён (thr > 0.1) и НАКАЗАН ⇒ инерция тела записана миру;")
    print("  · «глохнет» = педаль не жалась вовсе ⇒ поднять её нечему, недобор ни при чём;")
    print("  · «НЕДОБОР» = сколько штрафа отнял член 0.15·max(0, thr − pace) в среднем по газу;")
    print(f"  · «мёртвая» = кадр, где окно набрало {_VIGOR_MIN}; до него pace_floor = 0 ПО ПОСТРОЕНИЮ")

    # ── КТО СВЯЗЫВАЕТ ПЕДАЛЬ ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("КТО СВЯЗЫВАЕТ ПЕДАЛЬ (итог совпал с этим звеном, ±0.02)\n")
    print(f"{'сид':>4}{'привычка':>10}{'кап поля':>10}{'ВИГОР':>8}{'ничьё':>8}"
          f"{'ср.привычка':>13}{'ср.кап':>9}{'ср.вигор':>10}{'ср.итог':>9}")
    for s, a, _stamps, _gate, _acts in diag:
        habit, cap, vig, thr = a[:, 5], a[:, 6], a[:, 7], a[:, 8]
        b_h = np.abs(thr - habit) <= 0.02
        b_c = (np.abs(thr - cap) <= 0.02) & ~b_h
        b_v = (np.abs(thr - vig) <= 0.02) & ~b_h & ~b_c
        print(f"{s:>4}{b_h.mean():>10.0%}{b_c.mean():>10.0%}{b_v.mean():>8.0%}"
              f"{1 - (b_h | b_c | b_v).mean():>8.0%}{habit.mean():>+13.3f}{cap.mean():>+9.3f}"
              f"{vig.mean():>+10.3f}{thr.mean():>+9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
