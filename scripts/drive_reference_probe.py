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
STEREO = os.environ.get("DR_STEREO", "0") == "1"   # глубина ЗАРАБОТАННАЯ, а не даровая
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
    # ⊙ Плотность трафика — РУЧКА, а не умолчание. Мерено 08-07 (`world_richness_probe`): при
    # `traffic=0.05` в мире ВОСЕМЬ чужих машин, при 0.8 — СТО СОРОК ШЕСТЬ, и субстрат их видит
    # (видимая даль 254 → 30 высот глаза). «Мир беден» было свойством нашей настройки, не мира.
    world = MetaDriveWorld(lights=[], city=CITY, seed=seed,
                           traffic=float(os.environ.get("DR_TRAFFIC", 0.4)))
    rows, hits = [], Counter()
    steer = throttle = 0.0
    gate_frame = -1                                              # когда окно набрало _VIGOR_MIN
    # ⊙ ЖУРНАЛА ЕЗДЫ НЕТ: акт пишется с `store=False` (runtime_sensors:3828) и живёт ОДИН тик как
    # `_pending_motor_entry`. Но исход субстрат проставляет ЭТОМУ ЖЕ объекту следующим тиком ⇒
    # достаточно держать ссылку: команда придёт неокруглённой, штамп — настоящим, без моделирования.
    pend, seen = [], set()
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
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
        # ⊙⊙ ГЛУБИНА: ДАРОВАЯ ИЛИ ЗАРАБОТАННАЯ. `DR_STEREO=1` — не давать миру подсказывать, а
        # снять ВТОРОЙ ГЛАЗ и заставить субстрат заработать диспаритет самому (`_earned_disparity`).
        # ⚠ Рамка Игоря 08-07: «даровую глубину мы выпиливали везде и не раз, оно работает хуже» —
        # то есть даровая в гейте есть РЕГРЕСС, а не «просто не судится». База — человеческая,
        # 64 мм (та же, что у физической пары: `stereo_camera` вывела 63.9 мм из |T|).
        if STEREO:
            kw = dict(frame_right=world.render(eye_shift=0.064), depth=None,
                      semantic=world.semantic, nav=float(world.nav_hint()),)
        else:
            kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                      )
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  offroad=bool(getattr(world, "offroad", False)),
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
                     # ⊙ УРОВЕНЬ «вне дороги» берётся у САМОГО МИРА (`world.offroad`), а не из бита
                     # удара: бит 0 — про боль, и он перестанет нести уровень, а величина «сколько
                     # времени я вне полотна» от этого не должна ни исчезнуть, ни поехать.
                     float(bool(getattr(world, "offroad", False))),
                     1.0 if crashed else 0.0, float(cspeed or 0.0),
                     float(getattr(rt, "_motor_throttle", 0.0)),     # разведка (OU-блуждание тела)
                     # ⊙ НАМЕРЕНИЕ ПОЛЯ — потребное ускорение до достижимого темпа. Здесь стоял
                     # `2·v_open − 1`, кап песочницы; он снят 08-05 вместе со своим гейтом.
                     float(getattr(fld, "pedal", 0.0) or 0.0) if fld is not None else 0.0,
                     float(getattr(rt, "_pace_floor", 0.0)),         # ВИГОР
                     throttle, thr_prev, vo,
                     float(getattr(_vs, "_last_speed", 1.0) or 1.0), # своё чувство темпа (зум)
                     float(n_vh), float(world.lap),
                     # ⊙⊙ ОТВЕТ МИРА НА КОМАНДУ, прожитый ТЕЛОМ: продольная перегрузка есть прямое
                     # следствие педали, и она у мира уже посчитана. Сейчас субстрат выводит «мир
                     # ответил» из зрительного ЗУМА, а тело знает это напрямую — и `g_lon` доходит
                     # ровно до одного потребителя, где схлопнут с `g_lat` в `hypot` (:5229).
                     float(getattr(world, "g_lon", 0.0)), float(getattr(world, "g_lat", 0.0)),
                     # шкала покоя продольной грани — ею орган нормирует ответ мира (см. сверку)
                     float((getattr(rt, "_disc_scales", None) or {}).get("vest_lon", 0.0)),
                     # СЫРОЙ темп (до сглаживания) ⊕ строка, с которой он снят ⊕ согласие там
                     float(getattr(_vs, "_pace_raw", 0.0) or 0.0),
                     float(getattr(_vs, "_flow_row", 0.0) or 0.0),
                     float(getattr(_vs, "_flow_agree", 0.0) or 0.0)))
    stamps = list(getattr(rt, "_vigor_hist", []) or [])
    acts = [(list(e.command), e.outcome_rpe) for e in pend if getattr(e, "command", None)]
    return np.array(rows, dtype=float), hits, stamps, gate_frame, acts


def corr(u, v):
    if len(u) < 3 or np.std(u) < 1e-12 or np.std(v) < 1e-12:
        return float("nan")
    return float(np.corrcoef(u, v)[0, 1])


def _selfcheck(a: np.ndarray, acts: list) -> tuple:
    """САМОПРОВЕРКА: воспроизводит ли проба ФОРМУЛУ исхода из величин самого органа.

    ⚠ Прежняя сверка сравнивала окно вигора с исходами держимых актов; после того как окно стало
    хранить САМИ АКТЫ, такое сравнение выродилось бы в тождество — прибор проверял бы, что объект
    равен себе. Поэтому здесь пересчитывается САМА ФОРМУЛА:

        rpe = 0.15·((темп, если я на полотне, иначе 0) + команда · ответ_мира)
        ответ_мира = clip(g_lon / шкала_покоя_продольной_грани, −1, 1)

    Акт кадра k судится на кадре k+1: его команда — своя, а `g_lon`, «вне дороги» и авария —
    СЛЕДУЮЩЕГО кадра (мир уже шагнул этой командой); чувство темпа читается ПРОШЛЫМ (`_last_speed`
    обновляется в тике позже места штампа — установлено замером, а не предположено).
    ⊗ Акты, чей исход переписан следом пригодности (авария задним числом), из сверки исключаются:
    их значение по построению НЕ равно исходной формуле — в этом и смысл следа.
    """
    crash, zoom, glon, gscale = a[:, 3], a[:, 11], a[:, 14], a[:, 16]
    off = a[:, 2]
    bad = ok = 0
    for k, (cmd, rpe) in enumerate(acts):
        if rpe is None or len(cmd) < 2 or k + 1 >= len(a):
            continue
        if crash[k + 1] > 0.5 or float(rpe) < -0.2:      # удар и переписанные следом — не сюда
            continue
        pace = min(1.2, max(0.0, (zoom[k] - 1.0) / 0.04))
        # ⚠ шкала берётся ПРОШЛАЯ: штамп стоит в начале тика, а грань `vest_lon` обновляется ниже
        # по тому же тику (`_feel_load`) — то есть на момент штампа в ней лежит значение с кадра k
        gs = gscale[k] or 1e-3
        ans = min(1.0, max(-1.0, glon[k + 1] / gs))
        exp = 0.15 * ((0.0 if off[k + 1] > 0.5 else pace) + float(cmd[1]) * ans)
        if abs(exp - float(rpe)) < 1e-6:
            ok += 1
        else:
            bad += 1
    return (float(ok) / max(ok + bad, 1)), ok + bad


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
    # ⊙ Ветвей теперь ДВЕ, а не три: удар и всё остальное. «Глохнет = −0.05» снята 08-05 — не-акт
    # перестал штамповаться как проваленный акт, и при нулевой команде исход равен нулю САМ.
    # Некрашевая ветвь ограничена 0.15·(темп + thr·ответ) ∈ [−0.15, +0.33], удар ≤ −0.65 ⇒ порог
    # −0.2 разделяет их с большим запасом и не зависит от подбора.
    kind = np.where(rpe < -0.2, 0, np.where(cmd > 0.1, 1, 2))        # 0 удар · 1 акт · 2 не жал
    # ⊙ окно вигора теперь хранит САМИ АКТЫ и только те, где я действительно жал ⇒ сверяется его
    # СОСТАВ (сколько актов туда попало), а формула проверяется отдельно, в `_selfcheck`
    real = np.array([float(e.outcome_rpe) for e in stamps
                     if getattr(e, "outcome_rpe", None) is not None], dtype=float)
    k = int(len(real))
    agree = float("nan")
    return {"n": len(rpe), "cmd": cmd, "rpe": rpe, "kind": kind, "agree": agree, "k": k}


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
        spd, carx, off, crash, cspd, habit, cap, vig, thr, thr_prev, vo, zoom, nvh, lap, glon, glat = (
            a[:, i] for i in range(16))                  # 16 — шкала vest_lon · 17-19 — темп-диагностика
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

    # ── ЧЕМ СЪЕЗД СТÓИТ САМ ПО СЕБЕ ────────────────────────────────────────────────────────
    # ⊙⊙⊙⊙ ВОПРОС, ОТ КОТОРОГО ЗАВИСИТ, ЧЕМ ЛЕЧИТЬ. Если вне полотна медленнее — среда сама несёт
    # цену, и возврат окупается БЕЗ награды за него. Если одинаково — в этом мире съезд не стоит
    # ничего, и держать на дороге может только ЦЕЛЬ (маршрут лежит на полотне), а никак не кнут.
    print("\n" + "=" * 88)
    print("ЦЕНА СЪЕЗДА — что мир отвечает сам, без наказания\n")
    print(f"{'сид':>4}{'скорость НА':>13}{'скорость ВНЕ':>14}{'отношение':>11}"
          f"{'v_open НА':>11}{'v_open ВНЕ':>12}{'газ НА':>9}{'газ ВНЕ':>10}")
    for s, a, _st, _g, _ac in diag:
        spd, off, vo, thr = a[:, 0], a[:, 2], a[:, 10], a[:, 8]
        on, out = off < 0.5, off > 0.5
        f = lambda v, m: (float(v[m].mean()) if m.any() else float("nan"))  # noqa: E731
        r = (f(spd, out) / f(spd, on)) if (on.any() and f(spd, on) > 1e-9) else float("nan")
        print(f"{s:>4}{f(spd, on):>13.3f}{f(spd, out):>14.3f}{r:>11.2f}"
              f"{f(vo, on):>11.3f}{f(vo, out):>12.3f}{f(thr, on):>9.3f}{f(thr, out):>10.3f}")
    print("  ⚠ отношение ≈ 1 ⇒ трава едет как асфальт: цена съезда в этом мире НЕ СУЩЕСТВУЕТ,")
    print("    и «поощрять возврат» придётся целью, а не средой")

    # ── ОТВЕЧАЕТ ЛИ МИР НА ПЕДАЛЬ ──────────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("ОТВЕТ МИРА НА КОМАНДУ — телом (g_lon), а не зрительным зумом\n")
    print(f"{'сид':>4}{'g_lon при газе':>16}{'g_lon при нуле':>16}{'corr(газ,g_lon)':>17}"
          f"{'corr(зум,g_lon)':>17}{'|g_lat|':>9}{'corr(темп,V)':>14}{'темп макс':>11}{'V макс':>9}"
          f"{'ПЕРЕОЦЕНКА':>12}")
    for s, a, _st, _g, _ac in diag:
        spd, thr, zoom, glon, glat = a[:, 0], a[:, 8], a[:, 11], a[:, 14], a[:, 15]
        gas = thr > 0.1
        c1 = corr(thr[1:], glon[1:]); c2 = corr(zoom[1:], glon[1:])
        # ⊙⊙ ЗНАЕТ ЛИ ТЕЛО, КАК БЫСТРО ОНО ИДЁТ. `speed_frac` = (зум−1)/0.04, зажат сверху единицей,
        # и именно он даёт полю `v_now`. Если связь с настоящей скоростью слаба или упирается в
        # потолок — поле СЧИТАЕТ, что машина уже на проектном темпе, и тормозит на разгоне.
        pace = np.clip((zoom - 1.0) / 0.04, 0.05, None)
        # ⊙⊙ ПЕРЕОЦЕНКА — во сколько раз чувство темпа расходится с истиной ПО УРОВНЮ, а не по
        # форме. Проектная скорость объявлена как 8.3 м/с (`carla_host.V_DESIGN_H` при высоте глаза
        # 1.5 м), мир отдаёт скорость в м/с ⇒ истинная доля = V/8.3. Если отношение около единицы —
        # ошибка в ФОРМЕ (шум, запаздывание); если оно устойчиво кратно — ошибка в ЕДИНИЦАХ, и
        # искать надо, ЧЬЯ высота глаза и чей интервал участвуют в переводе.
        _true = spd / 8.3
        _ov = float(pace[_true > 0.05].mean() / max(_true[_true > 0.05].mean(), 1e-6)) \
            if (_true > 0.05).any() else float("nan")
        print(f"{s:>4}{(glon[gas].mean() if gas.any() else np.nan):>16.4f}"
              f"{(glon[~gas].mean() if (~gas).any() else np.nan):>16.4f}"
              f"{c1:>+17.3f}{c2:>+17.3f}{np.abs(glat).mean():>9.3f}"
              f"{corr(pace, spd):>+14.3f}{pace.max():>11.3f}{spd.max():>9.2f}{_ov:>12.2f}")
    print("  ⊙ если corr(газ, g_lon) заметно выше corr(зум, g_lon) — тело знает ответ мира ЛУЧШЕ,")
    print("    чем зрение, и исход акта надо читать им (сейчас читается зумом)")

    # ── ЧЬЯ ВИНА В ПОКАДРОВОЙ СЛАБОСТИ ТЕМПА ───────────────────────────────────────────────
    # ⊙⊙ Три кандидата названы и здесь РАЗДЕЛЯЮТСЯ: сглаживание (сырое против фильтрованного) ·
    # слепые кадры (ни одна строка не дала кандидата) · выбор строки (гуляет ли она и с каким
    # согласием). Величина, которой живёт поле, — сглаженная; сырая тут только как контроль.
    print("\n" + "=" * 88)
    print("ЧУВСТВО ТЕМПА — ЧЬЯ ВИНА В ПОКАДРОВОЙ СЛАБОСТИ\n")
    print(f"{'сид':>4}{'corr сглаж.':>13}{'corr СЫРОЙ':>13}{'слепых':>9}"
          f"{'согласие':>11}{'строк':>8}{'строка мед':>12}{'сырой макс':>12}")
    for s, a, _st, _g, _ac in diag:
        spd, zoom, raw, row, agr = a[:, 0], a[:, 11], a[:, 17], a[:, 18], a[:, 19]
        pace = np.clip((zoom - 1.0) / 0.04, 0.05, None)
        blind = float((raw <= 1e-9).mean())
        print(f"{s:>4}{corr(pace, spd):>+13.3f}{corr(raw, spd):>+13.3f}{blind:>9.0%}"
              f"{agr.mean():>11.3f}{len(np.unique(np.round(row))):>8}"
              f"{np.median(row):>12.1f}{raw.max():>12.3f}")
    print("  ⊙ сырой заметно выше сглаженного ⇒ виновата ЗАДЕРЖКА ФИЛЬТРА;")
    print("    оба низки при большой доле слепых ⇒ виновато САМО ИЗМЕРЕНИЕ;")
    print("    строк мало (1-2) ⇒ выбор строки не работает и Land & Lee не задействован")

    # ── ЗАМОК ──────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("ЗАМОК ВИГОРА — ветви штампов (пересчёт из своей команды ⊕ своего чувства темпа)\n")
    print(f"{'сид':>4}{'штампов':>9}{'удар':>7}{'АКТ':>7}{'не жал':>9}"
          f"{'акт наказан':>13}{'доля ≥0':>9}{'сверка':>9}{'ср.команда':>12}{'ср.исход':>10}"
          f"{'мёртвая':>9}")
    for s, a, stamps, gate, acts in diag:
        b = _branches(acts, stamps)
        if not b.get("n"):
            print(f"{s:>4}{'актов со штампом нет':>50}")
            continue
        kind, rpe, cmd = b["kind"], b["rpe"], b["cmd"]
        g = kind == 1
        neg_gas = float((rpe[g] < 0).mean()) if g.any() else float("nan")
        sc, sc_n = _selfcheck(a, acts)
        print(f"{s:>4}{b['n']:>9}{(kind == 0).mean():>7.0%}{g.mean():>7.0%}"
              f"{(kind == 2).mean():>9.0%}{neg_gas:>13.0%}{(rpe[g] >= 0).mean() if g.any() else np.nan:>9.0%}"
              f"{sc:>9.0%}{(cmd[g].mean() if g.any() else np.nan):>12.3f}"
              f"{rpe.mean():>10.4f}{(gate if gate >= 0 else -1):>9}")
        print(f"      ⊙ окно вигора: {b['k']} актов · формула воспроизведена на {sc_n} актах")
    print("\n  ⚠ сверка < 100% ⇒ журнал и окно разошлись, и ВЕТВИ ЧИТАТЬ НЕЛЬЗЯ")
    print("  · «акт наказан» = жал (thr > 0.1) и получил минус ⇒ мир не ответил на команду;")
    print("  · «не жал» больше НЕ штрафуется: при нулевой команде исход равен нулю сам собой;")
    print(f"  · «мёртвая» = кадр, где окно набрало {_VIGOR_MIN}; до него вигор 0 ПО ПОСТРОЕНИЮ")

    # ── КТО СВЯЗЫВАЕТ ПЕДАЛЬ ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("ЧТО СТОИТ ЗА ПЕДАЛЬЮ (итог совпал с этим звеном, ±0.02)\n")
    print(f"{'сид':>4}{'разведка':>10}{'НАМЕРЕНИЕ':>11}{'вигор':>8}{'ничьё':>8}"
          f"{'ср.разведка':>13}{'ср.намер.':>11}{'ср.вигор':>10}{'ср.итог':>9}")
    for s, a, _stamps, _gate, _acts in diag:
        habit, want, vig, thr = a[:, 5], a[:, 6], a[:, 7], a[:, 8]
        b_h = np.abs(thr - habit) <= 0.02
        b_c = (np.abs(thr - want) <= 0.02) & ~b_h
        b_v = (np.abs(thr - vig) <= 0.02) & ~b_h & ~b_c
        print(f"{s:>4}{b_h.mean():>10.0%}{b_c.mean():>11.0%}{b_v.mean():>8.0%}"
              f"{1 - (b_h | b_c | b_v).mean():>8.0%}{habit.mean():>+13.3f}{want.mean():>+11.3f}"
              f"{vig.mean():>+10.3f}{thr.mean():>+9.3f}")
    print("  ⊙ «ничьё» теперь НОРМА, а не дефект: итог = намерение ⊕ разведка, взвешенная открытостью,")
    print("    и совпадать с ОДНИМ звеном ему больше незачем — вигор с педали снят вовсе")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
