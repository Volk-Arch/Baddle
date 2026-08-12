"""vigor_probe — есть ли у субстрата величина «насколько сейчас стоит стараться».

Педаль сегодня складывается из трёх звеньев (`city_throttle_probe`), и ни одно не отвечает на
вопрос «можно ли быстрее»: поле даёт ПОТОЛОК (v_open — проба вокруг текущего темпа, вверх не
меряет), память команд даёт «что я тут делал», а величину темпа фактически задаёт храповик
`_pace_floor` — константа 0.08 за тик, растущая пока поле не возражает.

У животного эту роль играет ВИГОР: тонический дофамин ≈ средняя скорость вознаграждения в среде
(Niv, Shadmehr — в богатой среде движения быстрее, в бедной медленнее; базальные ганглии задают
энергичность, а не выбор). Это скаляр, а не поиск по эпизодам, и у нас поток исходов для него
уже течёт: `outcome_rpe` дописывается КАЖДОМУ моторному акту следующим тиком.

Проба НЕ строит вигор — она спрашивает, годится ли поток на эту роль:

  1. РАСПРЕДЕЛЕНИЕ. Если средняя награда не варьируется, вигор станет константой — ровно та яма,
     в которой сидели `conf` (медиана = 90-й перцентиль = максимум) и сходство вспомненного
     (0.993). Печатаю перцентили по трём окнам (быстрое/среднее/медленное).
  2. РАЗЛИЧАЕТ ЛИ СРЕДЫ. Вигор осмыслен, только если в городе он НИЖЕ, чем на кольце: там теснее,
     аварийнее и объективно нельзя быстрее. Один и тот же — величина пустая.
  3. ЧТО ОН ЗАМЕНИТ. Рядом печатается храповик: если вигор ходит там же, где `_pace_floor`, он
     занимает его место, а не добавляется к нему (литмус — кода должно стать МЕНЬШЕ).
  4. ⚠ КОНТУР ОБРАТНОЙ СВЯЗИ. Награда за езду сама содержит темп (`0.05 + 0.15·pace`), поэтому
     вигор→газ→темп→вигор — петля С ПОЛОЖИТЕЛЬНЫМ знаком, ограниченная только авариями. Печатаю
     corr(вигор, темп) и вигор ПЕРЕД аварией против чистой езды: если перед бедой он не падает,
     вигор ничего не предупредит и разгонит машину в стену.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vigor_probe.py [кадров]
     VG_CITY=0 — кольцо · VG_SEED — сид
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
SEED = int(os.environ.get("VG_SEED", 2))
CITY = os.environ.get("VG_CITY", "1") == "1"
# Окна усреднения В ТИКАХ акта. Быстрое ≈ пара секунд, медленное ≈ полкруга: у вигора должен быть
# СВОЙ темп, и какой именно — часть вопроса (принцип окна: регулятор не управляет процессом реже
# собственной выборки, но и не быстрее, чем набирается статистика исходов).
WINDOWS = (25, 100, 400)

from utils.determinism import pin  # noqa: E402

pin()


def main():
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=SEED)
    rows, rpes = [], []
    steer = throttle = 0.0
    seen_ids = set()
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        # ⊗⊗ ИСХОДЫ БЕРУТСЯ ИЗ `_vigor_hist`, А НЕ ИЗ ЖУРНАЛА АКТОВ — и это не удобство, а
        # исправление РАЗЪЕХАВШЕГОСЯ ОБЪЯВЛЕНИЯ. Акт вождения пишется с `store=False`
        # («It is no longer STORED. Nothing reads driving out of the log any more»), значит журнал
        # вождения не содержит ВООБЩЕ. Проба же читала его — и потому давала «оценённых актов 0»
        # и падала на `np.percentile` по пустому. ⚠ Найдено 08-01; ошибка была НЕ в субстрате:
        # поток исходов течёт (119 оценок за 120 кадров, σ 1.71, 68 различных значений), просто
        # не там, куда смотрели. ⇒ «проба, питающаяся нулём» бывает и со стороны прибора.
        # ⊗⊗ И ЗДЕСЬ ЖЕ БЫЛА ВТОРАЯ ПОЛОВИНА ТОЙ ЖЕ ОШИБКИ, прожившая с 08-01 до 08-12: источник
        # исправили, а ПОЛЕ нет. `_vigor_hist` держит `ActionLogEntry`, не числа, и `float(entry)`
        # роняет пробу с `TypeError` — то есть проба не запускалась ВООБЩЕ, а ни один текстовый
        # сигнал этого не видит: мёртвых имён нет, проза свежая. Организм читает у записи
        # `outcome_rpe` (`runtime_sensors`, пол вигора) — читаем так же.
        # ⚠ `outcome_rpe is None` значит «исход ещё не проставлен следующим тиком», и ноль вместо
        # него был бы ВЫДУМАННЫМ исходом. Пропускаем, как организм.
        def _rpe(e):
            v = getattr(e, "outcome_rpe", None)
            return None if v is None else float(v)

        _vh = list(getattr(rt, "_vigor_hist", []) or [])
        if len(_vh) > len(seen_ids):          # дек ещё не полон — новое видно приростом длины
            rpes.extend(v for v in map(_rpe, _vh[len(seen_ids):]) if v is not None)
            seen_ids.update(range(len(_vh)))
        elif _vh:                             # дек полон: за тик добавляется РОВНО один исход
            _v = _rpe(_vh[-1])
            if _v is not None:
                rpes.append(_v)
        _vs = getattr(rt, "_video_stream", None)
        _fld = getattr(_vs, "_last_field", None)
        rows.append((float(world.lap), len(rpes),
                     float(np.mean(rpes[-WINDOWS[0]:]) if rpes else 0.0),
                     float(np.mean(rpes[-WINDOWS[1]:]) if rpes else 0.0),
                     float(np.mean(rpes[-WINDOWS[2]:]) if rpes else 0.0),
                     float(getattr(rt, "_pace_floor", 0.0)), throttle, float(world.speed),
                     float(getattr(_fld, "v_open", None) or 0.0) if _fld is not None else 1.0,
                     1.0 if crashed else 0.0))

    a = np.array(rows, dtype=float)
    lap, n_r, v_fast, v_mid, v_slow, pf, thr, spd, vo, crash = (a[:, i] for i in range(10))
    tag = "ГОРОД" if CITY else "кольцо"
    print(f"кадров {len(a)} · {tag} · сид {SEED} · оценённых актов {int(n_r[-1])} · "
          f"аварий {int(crash.sum())} · кругов {lap.max() + 1:.0f}\n")

    r = np.array(rpes, dtype=float)
    print(f"  СЫРОЙ ИСХОД за акт: медиана {np.median(r):+.3f} · среднее {r.mean():+.3f} · "
          f"10-й {np.percentile(r, 10):+.3f} · 90-й {np.percentile(r, 90):+.3f} · "
          f"доля < 0 {(r < 0).mean():.0%}")
    print("\n  ВИГОР (скользящая средняя исхода) — варьируется ли он вообще:")
    print(f"{'окно':>8}{'медиана':>10}{'10-й':>10}{'90-й':>10}{'размах':>10}{'σ':>9}")
    for nm, v in zip(WINDOWS, (v_fast, v_mid, v_slow)):
        print(f"{nm:>8}{np.median(v):>+10.3f}{np.percentile(v, 10):>+10.3f}"
              f"{np.percentile(v, 90):>+10.3f}{np.percentile(v, 90) - np.percentile(v, 10):>10.3f}"
              f"{v.std():>9.3f}")

    print("\n  ПО КРУГАМ (вигор-100 · храповик · газ · скорость · v_open):")
    for L in sorted(set(lap.tolist())):
        s = lap == L
        if s.sum() < 30:
            continue
        print(f"    круг {int(L)} ({int(s.sum()):>4} кадров): вигор {v_mid[s].mean():>+7.3f} · "
              f"храповик {pf[s].mean():>6.3f} · газ {thr[s].mean():>+6.3f} · "
              f"скорость {spd[s].mean():>5.3f} · v_open {vo[s].mean():>5.3f}")

    # ⚠ КОНТУР: награда содержит темп, значит вигор может просто ЕХАТЬ ЗА газом, ничего не решая
    def _c(x, y):
        if x.std() < 1e-9 or y.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])
    print(f"\n  СВЯЗИ: вигор↔газ {_c(v_mid, thr):+.3f} · вигор↔скорость {_c(v_mid, spd):+.3f} · "
          f"вигор↔храповик {_c(v_mid, pf):+.3f} · храповик↔газ {_c(pf, thr):+.3f}")

    # предупреждает ли вигор о беде: его значение за ~1.5 с ДО аварии против кадров без аварий рядом
    idx = np.where(crash > 0)[0]
    pre = np.array([v_mid[max(0, j - 25):j].mean() for j in idx if j > 25])
    quiet_mask = np.ones(len(v_mid), bool)
    for j in idx:
        quiet_mask[max(0, j - 40):min(len(v_mid), j + 40)] = False
    quiet = v_mid[quiet_mask]
    if len(pre) and len(quiet):
        se = float(np.sqrt(pre.var() / max(1, len(pre)) + quiet.var() / max(1, len(quiet))))
        print(f"  ПЕРЕД АВАРИЕЙ вигор {pre.mean():+.3f} (n={len(pre)}) против чистой езды "
              f"{quiet.mean():+.3f} → Δ {pre.mean() - quiet.mean():+.3f} ± {2 * se:.3f} (2·SE)")
        print("  ⚠ если Δ в пределах 2·SE — вигор беду НЕ предупреждает и в стену разгонит")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
