"""city_throttle_probe — ЧЕМ ЖИВЁТ ПЕДАЛЬ: абсолютом или разностью.

⊗ ПРЕЖНИЙ ВОПРОС ЭТОЙ ПРОБЫ СНЕСЁН ВМЕСТЕ СО СВОИМ ТРАКТОМ. Она спрашивала, какое из трёх звеньев
связывает газ — привычка · `max(throttle, вигор)` · `min(throttle, 2·v_open − 1)`. Двух последних
звеньев в моторе НЕТ с 08-05: кап песочницы снят (мир сменился на ускорительную педаль), вигор снят
с пола педали (темп говорит физика прибытия). Проба считала «кап» формулой, которой никто не
исполняет, и потому мерила СТЕНД. ⊙ Гейт, который не гоняют, стареет как запись.

## ⊙⊙⊙⊙ ВЕЛИЧИНА ПОТРЕБИТЕЛЯ — НАЗВАНА ДО ЗАМЕРА

У поля ДВА выхода в мотор, и живут они РАЗНЫМИ величинами (`runtime_sensors`: `throttle =
pedal + clip(v_open,0,1)·OU`):

    УРОВЕНЬ команды   ← `pedal`   потребитель живёт РАЗНОСТЬЮ с текущим темпом
    ШИРИНА разведки   ← `v_open`  потребитель живёт ОТКРЫТОСТЬЮ акта (Гибсон: тесно — щупать
                                  нечем; просторно — форай широкий), то есть своим РАЗМАХОМ

⇒ спрашивать «абсолют или разность» надо ОТДЕЛЬНО по каждому выходу, и ответы могут быть разными.

## ⚠⚠ ХАРНЕСС ЭТОЙ ПРОБЫ ТОЖЕ БЫЛ ПЕСОЧНИЧНЫЙ, И ЭТО ВАЖНЕЕ ВОПРОСА

Вопрос переписан, а `depth=world.depth` — ДАРОВАЯ ГЛУБИНА — приехал вместе с файлом. Весь закон
темпа (`v_sight` → `v_plan` → `v_open`) читает глубину, значит меряемая величина была бы не той,
какой субстрат живёт: мир подсказывает 384 м зрения, честная стереопара даёт ~19 м.
⊗ И вердикт от этого ПЕРЕВОРАЧИВАЛСЯ: ② давало 12% (FAIL) на даровой и 15% (PASS) на заработанной.
⇒ харнесс взят у ЭТАЛОНА (`drive_reference_probe`), а имена kwargs проверяются ВСЛУХ: сигнатура
`feed_video_frame` фильтрует их молча, и выпавшее имя дало бы честный прогон ДРУГОГО тракта.

## ПРЕ-РЕГИСТРАЦИЯ — два вопроса, два бара, и как читать ДО прогона

① **РАЗНОСТЬ УЖЕ СЧИТАЕТСЯ?** Роадмап (B10) утверждал: «публикуется доля ПРОЕКТНОЙ скорости,
   разность с текущим темпом не считает никто». По дереву это неверно: `pedal = (v_plan/v_now)² − 1`,
   а `v_plan/v_now ≡ v_open/_sf` тождественно. ⇒ проверяется ВОССТАНОВЛЕНИЕМ: `pedal` обязан
   собираться из пары (`v_open`, `_sf`) с машинной точностью.
   · гипотеза ВЕРНА  ⇒ невязка МАЛА (< 1e-6) на всех кадрах, кроме клипа `v_open = 1.3`;
   · гипотеза ЛОЖНА ⇒ невязка большая, и тогда роадмап прав, а я прочёл код неверно.
   ⚠ КАНАРЕЙКА: если восстановление не сходится, ОСТАЛЬНЫМ ДВУМ ОТВЕТАМ ВЕРИТЬ НЕЛЬЗЯ — они
   стоят на том же чтении органа.

② **МНОЖИТЕЛЬ ЖИВЁТ В СВОЕЙ ШКАЛЕ?** Это класс КОНУСА (08-11: вход жил в 4% своей шкалы) и
   класс ПЕДАЛИ (08-05: абсолютная шкала не работала, отношение работало). Множитель, прибитый к
   одному значению, есть константа, переодетая в величину.
   · бар: размах p5..p95 у `clip(v_open,0,1)` **≥ 0.15** из [0,1] И σ **≥ 0.05** — иначе ПРИБИТ.

⊗ ТРЕТЬИМ ВОПРОСОМ ЗДЕСЬ СТОЯЛ `shed`, И ОН ЗАКРЫТ СНОСОМ: `shed = 1 − v_open/_sf` оказался ТРЕТЬЕЙ
записью того же отношения (невязка против формулы РОВНО 0.0 на 1400 кадрах), а читателем — одна
текстовая строка отладочного вьюера. Проверять больше нечего: величины в дереве нет.

⚠ И рядом ВСЕГДА исход (аварии по видам ⊕ скорость): «стало тише» и «перестал ехать» — разные
утверждения, и без аварий они неотличимы.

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
_VO_CLIP = 1.3                       # потолок публикации `v_open` (eye_field), выше него связь рвётся

from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def main():
    import inspect
    from collections import Counter

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    # ⊗⊗⊗⊗ КАНАРЕЙКА ХАРНЕССА. Эта проба ДОСТАЛАСЬ ОТ ПЕСОЧНИЦЫ и вместе с вопросом несла её
    # харнесс: `depth=world.depth` — ДАРОВУЮ ГЛУБИНУ. Весь закон темпа (`v_sight` → `v_plan` →
    # `v_open`) читает глубину, значит на даровой мерилась бы величина, которой у субстрата НЕТ:
    # мир подсказывает 384 м зрения, честная стереопара даёт ~19 м. Здесь тот же харнесс, что у
    # ЭТАЛОНА (`drive_reference_probe`): глубину субстрат зарабатывает сам из пары.
    # ⊙ `feed_video_frame` фильтрует kwargs по сигнатуре ⇒ выпавшее имя УХОДИТ МОЛЧА и проба
    # честно отработает ДРУГОЙ тракт. Поэтому имена проверяются вслух, а не подаются на удачу.
    _need = {"frame_right", "offroad", "depth_law", "thin"}
    if not _need <= accepts:
        raise SystemExit(f"ХАРНЕСС РАЗОШЁЛСЯ С ЭТАЛОНОМ: нет {sorted(_need - accepts)} — "
                         f"мерить на этом нельзя")
    world = MetaDriveWorld(lights=[], city=CITY, seed=SEED)
    rows, hits = [], Counter()
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        # ⚠⚠ БИТ 0 — НЕ СОБЫТИЕ, А УРОВЕНЬ (`out_of_road` подмешивается каждый шаг), поэтому счёт по
        # всем битам был бы долей времени вне дороги под именем аварий. Правило взято у эталона.
        if int(kinds or 0) & ~1:
            hits["ударов"] += 1
        for _bit, _nm in _CRASH_KINDS.items():
            if int(kinds or 0) & _bit:
                hits[_nm] += 1
        _thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()))
        if not _thin:
            kw["frame_right"] = world.render_right()   # ⚠ правый глаз нужен ТОЛЬКО толстому тику
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  offroad=bool(getattr(world, "offroad", False)),
                  skip_recall=True, dt=0.06, thin=_thin)
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        if fld is None or getattr(fld, "v_open", None) is None:
            continue                                 # поля ещё нет — не наговаривать на него ничего
        # ⚠ `or 0.0` тут был БАГОМ в обратную сторону: закрытое поле (`v_open = 0.0`) ложилось на то
        # же значение, что «поля нет». Отсутствие поля теперь ПРОПУСКАЕТСЯ выше, а ноль читается нулём.
        rows.append((float(world.lap),
                     float(getattr(fld, "v_open")), float(getattr(fld, "_sf")),
                     float(getattr(fld, "pedal")),
                     float(getattr(rt, "_motor_throttle", 0.0)),   # собственное блуждание тела (OU)
                     throttle, float(world.speed),
                     float(bool(getattr(world, "offroad", False)))))

    a = np.array(rows, dtype=float)
    lap, vo, sf, ped, ou, thr, spd, offr = (a[:, i] for i in range(8))
    x = vo / np.maximum(sf, 1e-9)                    # отношение, из которого собраны ОБЕ величины
    live = vo < _VO_CLIP - 1e-9                      # вне потолка публикации связь обязана держаться

    print(f"кадров {len(a)} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED}\n")
    print(f"  ИСХОД: кругов {lap.max() + 1:.0f} · ударов {hits['ударов']} "
          f"({' · '.join(f'{k} {v}' for k, v in hits.most_common() if k != 'ударов') or '—'}) · "
          f"вне дороги {offr.mean():.1%} · скорость {spd.mean():.3f} · "
          f"доля газа {(thr > 0).mean():.0%} · ГЛУБИНА ЗАРАБОТАНА (стерео)\n")

    # ── ① РАЗНОСТЬ УЖЕ СЧИТАЕТСЯ? Восстановление педали из пары (v_open, _sf) ────────────────────
    ped_hat = np.clip(x * x - 1.0, -1.0, 1.0)
    r1 = np.abs(ped - ped_hat)
    ok1 = bool(live.any()) and float(r1[live].max()) < 1e-6
    print("  ① РАЗНОСТЬ С ТЕКУЩИМ ТЕМПОМ — считает ли её кто-нибудь")
    print(f"      pedal против (v_open/_sf)² − 1 : невязка max {r1[live].max() if live.any() else float('nan'):.2e}"
          f" · медиана {np.median(r1[live]) if live.any() else float('nan'):.2e}"
          f" · кадров вне клипа {live.mean():.0%}")
    print(f"      {'✔ ПЕДАЛЬ И ЕСТЬ ЭТА РАЗНОСТЬ' if ok1 else '✘ НЕ ВОССТАНАВЛИВАЕТСЯ — читать орган заново'}"
          f" · сама педаль доходит до акта (`reach_act_probe`, канарейка)")

    # ── ② МНОЖИТЕЛЬ ЖИВЁТ В СВОЕЙ ШКАЛЕ? ─────────────────────────────────────────────────────────
    op = np.clip(vo, 0.0, 1.0)                       # ровно то, что берёт мотор множителем форая
    p5, p50, p95 = (float(np.percentile(op, q)) for q in (5, 50, 95))
    span, sd = p95 - p5, float(op.std())
    ok2 = span >= 0.15 and sd >= 0.05
    print("\n  ② ШИРИНА РАЗВЕДКИ — множитель `clip(v_open,0,1)` в своей шкале [0,1]")
    print(f"      p5 {p5:.3f} · медиана {p50:.3f} · p95 {p95:.3f} · σ {sd:.3f} → размах {span:.3f}"
          f" = {span:.0%} шкалы")
    print(f"      {'✔ ЖИВОЙ' if ok2 else '✘ ПРИБИТ — множитель есть константа, переодетая в величину'}"
          f" (бар: размах ≥ 0.15 И σ ≥ 0.05)")
    # ⊙⊙ ПРИБИТ ≠ МЁРТВ, и различить их обязан САМ прибор: «12% шкалы» бывает и оттого, что шкала
    # чужая (класс КОНУСА — лечится переносом на свою), и оттого, что величина есть ШУМ (тогда
    # перенос усилит шум). Различает СТРУКТУРА РЯДА: у шума соседние кадры независимы.
    _d = op - op.mean()
    ac1 = float((_d[:-1] * _d[1:]).mean() / max(_d.var(), 1e-12))
    print(f"      структура ряда: автокорр(лаг 1) {ac1:+.3f} — "
          f"{f'ВЕЛИЧИНА, а не шум ⇒ {span:.0%} есть настоящий размах' if ac1 > 0.5 else 'близко к шуму ⇒ переносить нечего'}")
    print(f"      вклад в команду: |форай| {np.abs(op * ou).mean():.3f} против |уровня| "
          f"{np.abs(ped).mean():.3f} — во сколько раз уровень громче: "
          f"{np.abs(ped).mean() / max(np.abs(op * ou).mean(), 1e-9):.1f}×")

    print("\n  ПО КРУГАМ (v_open · _sf · отношение · педаль · итог · скорость):")
    for L in sorted(set(lap.tolist())):
        s = lap == L
        if s.sum() < 30:
            continue
        print(f"    круг {int(L):>2} · кадров {int(s.sum()):>4} · v_open {vo[s].mean():>5.3f}"
              f" · sf {sf[s].mean():>5.3f} · x {x[s].mean():>5.3f} · педаль {ped[s].mean():>+6.3f}"
              f" · итог {thr[s].mean():>+6.3f} · скорость {spd[s].mean():>5.3f}")

    print(f"\n  ГЕЙТ: ① {'PASS' if ok1 else 'FAIL'} · ② {'PASS' if ok2 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
