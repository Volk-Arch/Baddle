"""ИНВЕНТАРИЗАЦИЯ ТРАКТА ЗРЕНИЯ — сколько раз за ОДИН тик зовётся каждый орган, и совпадают ли
величины, посчитанные дважды. Прибор, а не правка: ничего не меняет, только считает.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scratchpad/tract_inventory.py
"""
import os
import sys

_ROOT = r"C:\git\Baddle"
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
FRAMES = int(os.environ.get("TI_FRAMES", 24))

CALLS = {}
SNAP = {}


def _count(name):
    CALLS[name] = CALLS.get(name, 0) + 1


def main():
    import process.video as V
    import process.figure_ground as FG
    import process.scene as SC
    import api.runtime_sensors as RS
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    # ── обёртки-счётчики (ничего не меняют, только считают) ──────────────────
    _fig0 = FG.figure

    def fig_counted(near, floor, noise=0.0, *a, **kw):
        _count("figure_ground.figure")
        out = _fig0(near, floor, noise, *a, **kw)
        # ⚠⚠ СРАВНИВАТЬ НАДО ВНУТРИ ОДНОГО ТИКА, А НЕ ПОСЛЕДНИЕ ДВЕ ОДНОЙ ФОРМЫ. Первая редакция
        # копила все карты подряд, и после снятия дубля «две `figure` одной формы» стали двумя
        # СОСЕДНИМИ КАДРАМИ — прибор показывал 41% расхождения там, где просто ехал мир. Тот же
        # класс, что уже ловили в доме: срез, который сам себе изготавливает находку.
        SNAP.setdefault("tick", []).append(np.asarray(out, float))
        return out
    FG.figure = fig_counted
    V._figure_fg = fig_counted
    SC_fig = SC.Scene._figure

    def scene_fig(self):
        _count("Scene._figure")
        return SC_fig(self)
    SC.Scene._figure = scene_fig

    _seg0 = V._segment_objects

    def seg_counted(*a, **kw):
        _count("_segment_objects")
        _count("_segment_objects(scene=%s)" % ("ЖИВАЯ" if kw.get("scene") is not None else "СВОЯ"))
        return _seg0(*a, **kw)
    V._segment_objects = seg_counted
    RS._segment_objects = seg_counted

    _ed0 = V._earned_disparity

    def ed_counted(*a, **kw):
        _count("_earned_disparity")
        return _ed0(*a, **kw)
    V._earned_disparity = ed_counted

    from process import saccade as SA
    _hold0 = SA.hold_gaze

    def hold_counted(prio, state):
        _count("hold_gaze")
        SNAP.setdefault("gaze_states", set()).add(id(state))
        return _hold0(prio, state)
    SA.hold_gaze = hold_counted
    V.hold_gaze = hold_counted

    # ⊙ ПЕРЕБОР СНЕСЁН 08-18 — на его месте два преемника, и считать надо ИХ. Прибор, оставшийся
    # считать снесённый орган, падает на импорте: инвентарь обязан идти следом за трактом.
    _tri0 = V.triangulate

    def tri_counted(*a, **kw):
        _count("triangulate")
        return _tri0(*a, **kw)
    V.triangulate = tri_counted
    import process.eye_field as EF
    _und0 = V._undo_travel

    def und_counted(*a, **kw):
        _count("_undo_travel")
        return _und0(*a, **kw)
    V._undo_travel = und_counted

    import process.figure_ground as _FG2
    _ext0 = _FG2.extend_by_look

    def ext_counted(lab, unlike, *a, **kw):
        _count("extend_by_look")
        import numpy as _np
        out = _ext0(lab, unlike, *a, **kw)
        _b, _a2 = int(_np.asarray(lab).max()), int(_np.asarray(out).max())
        SNAP.setdefault("ext", []).append((_b, _a2,
                                           float((_np.asarray(out) > 0).mean()
                                                 - (_np.asarray(lab) > 0).mean())))
        return out
    _FG2.extend_by_look = ext_counted
    SC.extend_by_look = ext_counted

    _sa0 = V._sample_angles

    def sa_counted(*a, **kw):
        _count("_sample_angles")
        return _sa0(*a, **kw)
    V._sample_angles = sa_counted

    _wf0 = EF.wave_field

    def wf_counted(*a, **kw):
        _count("wave_field")
        return _wf0(*a, **kw)
    EF.wave_field = wf_counted

    _vf0 = RS.Runtime.feed_visual_field if hasattr(RS, "Runtime") else None
    rt = Runtime(auto_load=False)
    _vfm = type(rt).feed_visual_field

    def vf_counted(self, *a, **kw):
        _count("feed_visual_field")
        return _vfm(self, *a, **kw)
    type(rt).feed_visual_field = vf_counted
    _som = type(rt).see_object

    def so_counted(self, *a, **kw):
        _count("see_object")
        _count("see_object(scene=%s)" % ("ЖИВАЯ" if kw.get("scene") is not None else "НЕТ"))
        out = _som(self, *a, **kw)
        if isinstance(out, dict) and out.get("static"):
            _count("see_object → ВЫШЕЛ ПО change-gate (сегментации НЕ БЫЛО)")
        return out
    type(rt).see_object = so_counted

    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    st = th = 0.0
    ticks = 0
    try:
        for i in range(FRAMES):
            w.step(0.06, steer=st, throttle=0.3)
            fr = w.render()
            crashed, cspeed, kinds = w.take_hits()
            thin = (i % 3 != 0)
            kw = dict(depth=None, semantic=w.semantic, nav=float(w.nav_hint()),
                      depth_law=w.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                      offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                kw["frame_right"] = w.render_right()
            import inspect
            acc = set(inspect.signature(rt.feed_video_frame).parameters)
            if i == 8:                      # считаем с «прогретого» тика
                CALLS.clear()
                SNAP.pop("figs", None)
            SNAP["tick"] = []
            rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
            if i >= 8 and not thin:
                ticks += 1
                # ⊙ пары ОДНОЙ ФОРМЫ, посчитанные В ЭТОМ ЖЕ ТИКЕ, — только они и есть дубль
                _t = [f for f in SNAP.get("tick", []) if np.ndim(f) == 2]
                _by = {}
                for f in _t:
                    _by.setdefault(f.shape, []).append(f)
                for s, lst in _by.items():
                    if len(lst) >= 2:
                        d = np.abs(np.nan_to_num(lst[0]) - np.nan_to_num(lst[1]))
                        SNAP.setdefault("dupes", []).append(
                            (s, float(np.median(d)), float(np.max(d)), float((d > 1e-9).mean())))
            st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0))
    finally:
        w.close()

    print("=" * 88)
    print(f"ИНВЕНТАРИЗАЦИЯ ТРАКТА — {ticks} ТОЛСТЫХ тиков (кадров {FRAMES}, считаем с 9-го)")
    print("=" * 88)
    # ⊙ ЛИЧНОСТЬ ПРЕДМЕТА НА ЕЗДЕ — та величина, ради которой снимался change-gate. Вес обязан
    # расти от ВСТРЕЧИ: если он равен числу обработанных кадров, вещь набирает его СТОЯНИЕМ.
    _pr = getattr(rt, "_object_protos", None) or {}
    _wt = getattr(rt, "_object_weight", None) or {}
    print(f"\n⊙ ЛИЧНОСТИ на езде: {len(_pr)} · суммарный вес {sum(_wt.values()):.0f} · "
          f"вес на личность {(sum(_wt.values()) / max(len(_pr), 1)):.2f} (кадров {FRAMES})")
    print(f"\n{'орган':<40}{'вызовов':>10}{'на толстый тик':>18}")
    for k in sorted(CALLS):
        print(f"{k:<40}{CALLS[k]:>10}{CALLS[k] / max(ticks, 1):>18.2f}")
    ng = len(SNAP.get("gaze_states", ()))
    print(f"\n⊙ РАЗНЫХ ДЕРЖАТЕЛЕЙ ВЗГЛЯДА (id состояния): {ng}"
          + ("  ⚠⚠ ГЛАЗ НЕ ОДИН" if ng > 1 else "  ⭐ глаз один"))
    ex = SNAP.get("ext", [])
    if ex:
        import numpy as _np
        print(f"⊙ ДОСТРОЙКА НИЗА: вызовов {len(ex)} · областей до/после "
              f"{_np.mean([e[0] for e in ex]):.1f}/{_np.mean([e[1] for e in ex]):.1f} · "
              f"прирост покрытия {100 * _np.mean([e[2] for e in ex]):+.2f}% кадра")
    else:
        print("⚠⚠ ДОСТРОЙКА НИЗА НЕ ИСПОЛНЯЛАСЬ НИ РАЗУ")
    dup = SNAP.get("dupes", [])
    if not dup:
        print("⭐ ДУБЛЕЙ `figure` В ОДНОМ ТИКЕ НЕТ — каждая форма считается по разу")
    else:
        for s in sorted({d[0] for d in dup}):
            _r = [d for d in dup if d[0] == s]
            print(f"⚠⚠ ДУБЛЬ `figure` В ОДНОМ ТИКЕ, форма {s}: расхождение медиана "
                  f"{np.mean([d[1] for d in _r]):.4f} · макс {max(d[2] for d in _r):.4f} · "
                  f"доля различающихся {np.mean([d[3] for d in _r]):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
