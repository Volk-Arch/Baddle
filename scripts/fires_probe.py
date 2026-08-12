"""fires_probe — СКОЛЬКО РАЗ каждый тракт вождения сработал за заезд.

Дважды за 07-28 нашлось одно и то же: механизм построен, подключён, описан в доках — и не
срабатывает НИ РАЗУ. `block == "semantic"` — 0 раз за 1400 кадров. `_ready["visual"]` читал
`_route_familiarity`, а та ровно 0.000 за всю историю кода. Ни то, ни другое не выглядит багом:
код исполняется, докстринг читается верно, тесты (которых нет) прошли бы.

⊙⊙⊙ Вопрос, который их ловит, — не «считается ли», а **сколько раз сработало**. Ноль — это не
«редко», это орган, существующий только по имени. Проба считает срабатывания ключевых гейтов
за один заезд и печатает их рядом, чтобы нули были видны сразу.

⚠ Что метрика НЕ говорит: частое срабатывание не значит полезное (гейт заземления был открыт на
~90% кадров и работал ЗАДОМ НАПЕРЁД). Она отвечает только на «жив ли тракт вообще» — но это первый
вопрос, и до 07-28 его никто не задавал.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/fires_probe.py [кадров]
     FP_CITY=1 — город
"""
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
SEED = int(os.environ.get("FP_SEED", 2))
CITY = os.environ.get("FP_CITY", "0") == "1"

from utils.determinism import pin  # noqa: E402

pin()

fires = Counter()


def _wrap(obj, name, key, fired=None):
    """Обернуть метод счётчиком. `fired` — предикат по результату (None = сам вызов есть срабатывание)."""
    orig = getattr(obj, name, None)
    if orig is None:
        fires[key + " (НЕТ МЕТОДА)"] = 0
        return

    def w(*a, **k):
        out = orig(*a, **k)
        fires[key] += 1 if (fired is None or fired(out, a, k)) else 0
        fires[key + " ·вызовов"] += 1
        return out
    setattr(obj, name, w)


def main():
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    # ── тракты, каждый из которых МОЖЕТ оказаться мёртвым ──────────────────────────
    _wrap(rt, "_ground_consequence", "заземление слова разрывом акта")
    _wrap(rt, "_emit_prediction_error", "ошибка предсказания (все)",
          fired=lambda o, a, k: True)
    _wrap(rt, "_route_step", "репер маршрута (место)")
    _wrap(rt, "_lay_stretch", "перегон: взгляд лёг")
    _wrap(rt, "_curious_about_object", "вопрос о предмете")
    _wrap(rt, "_detect_route_reper", "поворот-ориентир ·проверок")
    _pe_kinds = Counter()
    _orig_pe = rt._emit_prediction_error

    def _pe(kind, *a, **k):
        _pe_kinds[str(kind)] += 1
        return _orig_pe(kind, *a, **k)
    rt._emit_prediction_error = _pe

    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=None, city=CITY, seed=SEED)
    steer = throttle = 0.0
    field_states = Counter()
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
        _vs = getattr(rt, "_video_stream", None)
        _fld = getattr(_vs, "_last_field", None)
        if _fld is not None:
            field_states[str(getattr(_fld, "block", "none"))] += 1
        if float(getattr(rt, "_pace_floor", 0.0)) <= 1e-9:
            field_states["вигор на нуле"] += 1
        if getattr(rt, "_stretch_expect", None) is not None:
            field_states["ожидание перегона стоит"] += 1
        if getattr(rt, "_route_expect", None) is not None:
            field_states["ожидание места стоит"] += 1

    print(f"кадров {FRAMES} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED} · "
          f"кругов {world.lap + 1:.0f}\n")
    print("  СРАБОТАЛО ЗА ЗАЕЗД (0 = тракт существует только по имени):")
    for k in sorted(fires, key=lambda x: (-fires[x], x)):
        if k.endswith("·вызовов"):
            continue
        calls = fires.get(k + " ·вызовов")
        mark = "  ⚠ НОЛЬ" if fires[k] == 0 else ""
        print(f"    {k:<44} {fires[k]:>6}"
              + (f"   (вызван {calls})" if calls and calls != fires[k] else "") + mark)
    if _pe_kinds:
        print("\n  ошибки предсказания по видам: "
              + " · ".join(f"{k} {v}" for k, v in _pe_kinds.most_common()))
    print("\n  СОСТОЯНИЯ ПОЛЯ И ОЖИДАНИЙ (кадров из "
          f"{FRAMES}):")
    for k, v in field_states.most_common():
        print(f"    {k:<44} {v:>6}  ({v / FRAMES:.0%})")
    print(f"\n  карта: мест {len(rt._route_places.concepts()) if getattr(rt, '_route_places', None) else 0}"
          f" · перегонов {len(rt._stretch_views._durable_chunks) if getattr(rt, '_stretch_views', None) else 0}"
          f" · familiarity {float(getattr(rt, '_route_familiarity', 0.0)):.3f}"
          f" · риск-записей {len(getattr(rt, '_route_risk', {}) or {})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
