"""fovea_identity — ДЕЛАЕТ ЛИ ФОВЕЯ ЛИЧНОСТЬ. Гейт узла A.

РАМКА (литература 08-19, `vision-channel.md`): у человека периферия не индивидуализирует предмет —
она сводит СТАТИСТИКУ (ансамбль: цвет, ориентация, фактура), а «core object recognition» живёт в
фовее, и предел ставит скучивание, чья зона РАСТЁТ с эксцентриситетом. У нас же полный разбор граней
идёт по ВСЕМУ полю, и этаж никогда не спрашивает, куда смотрит глаз.

ЧТО МЕРЕНО 08-19 (`carla_truth_1024`, 130 кадров, 587 предъявлений):

    ЖИЗНЬ ЛИЧНОСТИ, кадров   тронутые фовеей 28.0 (n=8)   · никогда не тронутые 7.0 (n=30)
    по НАКРЫТИЮ маской       накрывшие фовею 27.0 (n=13)  · не накрывшие      7.0 (n=25)
    взгляд стои́т НА маске    52 из 130 кадров = 40%
    предъявлений внутри фовеи по центроиду                  11 из 587 = 1.9%

⇒ **ЛИЧНОСТЬ, НА ВЕЩЬ КОТОРОЙ ГЛАЗ ПОСМОТРЕЛ, ЖИВЁТ ВЧЕТВЕРО ДОЛЬШЕ.** А доживаемость по КОРЗИНАМ
эксцентриситета при этом ровная (45 · 25 · 34 · 41 · 20%) — то есть дело не в «периферия хуже видит»,
а в ТОМ, БЫЛА ЛИ ВЕЩЬ ФОВЕИРОВАНА ХОТЬ РАЗ. Узнавание есть АКТ, а не пассивное чтение поля.

⚠ Числа малы (n = 8-13 личностей) — это ПОКАЗАНИЕ, а не доказательство; гонять после всякой правки
взгляда, объектного этажа или сетчатки.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth_1024 .venv/Scripts/python.exe scripts/fovea_identity_probe.py [EC_N=130]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

from adapters.phase_visual import set_retina  # noqa: E402
from process.carla_host import EYE_H_M, v_design_h  # noqa: E402

_LAW = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M),
        "eye_h": float(EYE_H_M), "horizon_frac": 0.5, "heading_frac": 0.5}
DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth_1024"))
N = int(os.environ.get("EC_N", 40))
BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 1e9)]


def main() -> int:
    import inspect as _insp

    from api.runtime import Runtime
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    rp = os.path.join(DATA, "frames_right.npy")
    rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    seen = {b: 0 for b in BINS}
    live = {b: 0 for b in BINS}
    conf = {b: [] for b in BINS}
    born = {b: set() for b in BINS}
    prev_ids: set = set()
    ever_fov: set = set()      # ⊙ личности, которых глаз ХОТЬ РАЗ коснулся
    _fov_ids: set = set()      # ⊙ личности, чья МАСКА накрыла фовею
    life: dict = {}            # oid -> сколько кадров прожил
    gaze_on_mask = gaze_frames = 0
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        H, W = fr.shape[:2]
        set_retina(W)
        kw = dict(depth_law=_LAW, skip_recall=True, dt=0.06, thin=False)
        if rights is not None and i < len(rights):
            kw["frame_right"] = np.asarray(rights[i])
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")
                   and hasattr(getattr(rt, n, None), "_last_masks")), None)
        fov = getattr(vs, "_last_fovea", None)
        pos = getattr(rt, "_object_pos", None) or {}
        fc = getattr(rt, "_object_facet_conf", None) or {}
        cur = {s["id"] for s in (getattr(rt, "_object_last_seen", None) or [])}
        if fov is None or not cur:
            prev_ids = cur
            continue
        rad = max(float(fov["r"]) * min(H, W), 1.0)
        gaze_frames += 1
        _ms = getattr(rt, "_object_masks", None) or []
        _sc = getattr(vs, "_scene", None)
        if _ms and _sc is not None and getattr(_sc, "th_y", None) is not None:
            from process.video import _pixel_cells
            _jy, _jx = _pixel_cells(_LAW, _sc.th_y, _sc.th_x, (H, W))
            _gy = int(np.clip(float(fov["cy"]) * H, 0, H - 1))
            _gx = int(np.clip(float(fov["cx"]) * W, 0, W - 1))
            _cy, _cx = int(_jy[_gy]), int(_jx[_gx])
            if any(np.shape(m) == (len(_sc.th_y), len(_sc.th_x)) and bool(m[_cy, _cx]) for m in _ms):
                gaze_on_mask += 1
            _hit = [j for j, m in enumerate(_ms)
                    if np.shape(m) == (len(_sc.th_y), len(_sc.th_x)) and bool(m[_cy, _cx])]
            _big = sorted(range(len(_ms)), key=lambda j: -int(np.asarray(_ms[j]).sum()))[:5]
            for _r, _j in enumerate(_big):
                if _j in _hit and _r < len(sorted(cur)):
                    _fov_ids.add(sorted(cur)[_r])
        for oid in cur:
            p = pos.get(oid)
            if not p:
                continue
            dx = (float(p["cx"]) - float(fov["cx"])) * W
            dy = (float(p["cy"]) - float(fov["cy"])) * H
            e = float(np.hypot(dx, dy)) / rad          # ⊙ эксцентриситет В РАДИУСАХ ФОВЕИ
            for b in BINS:
                if b[0] <= e < b[1]:
                    seen[b] += 1
                    born[b].add(oid)
                    if oid in prev_ids:
                        live[b] += 1
                    if oid in fc:
                        conf[b].append(fc[oid])
                    if e < 1.0:
                        ever_fov.add(oid)
                    life[oid] = life.get(oid, 0) + 1
                    break
        prev_ids = cur
    tot = max(1, sum(seen.values()))
    print(f"\n  предъявлений {tot} · кадров {min(N, len(frames))} · {os.path.basename(DATA)}")
    print("\n  эксцентриситет   предъявл.   дожило   личностей   форма  цвет  структ  фактура")
    for b in BINS:
        if not seen[b]:
            continue
        nm = f"{b[0]:.0f}–{b[1]:.0f} r" if b[1] < 1e8 else f"> {b[0]:.0f} r"
        c = np.asarray(conf[b], float) if conf[b] else np.zeros((1, 4))
        print(f"    {nm:<14} {seen[b]:8d}  {live[b] / max(1, seen[b]) * 100:6.0f}%"
              f"   {len(born[b]):9d}   " + "  ".join(f"{v:5.2f}" for v in np.median(c, axis=0)))
    _cf = [v for k, v in life.items() if k in _fov_ids]
    _cp = [v for k, v in life.items() if k not in _fov_ids]
    print()
    print(f"  ПО НАКРЫТИЮ ФОВЕИ МАСКОЙ: накрывшие {np.median(_cf) if _cf else float(chr(110)+chr(97)+chr(110)):.1f}"
          f" кадров (n={len(_cf)}) · не накрывшие {np.median(_cp) if _cp else 0:.1f} (n={len(_cp)})")
    _f = [v for k, v in life.items() if k in ever_fov]
    _p = [v for k, v in life.items() if k not in ever_fov]
    print()
    print(f"  ВЗГЛЯД НА МАСКЕ: {gaze_on_mask}/{gaze_frames} кадров"
          f" = {gaze_on_mask / max(1, gaze_frames) * 100:.0f}%")
    _mf = float(np.median(_f)) if _f else float("nan")
    _mp = float(np.median(_p)) if _p else float("nan")
    print(f"  ЖИЗНЬ ЛИЧНОСТИ, кадров: тронутые фовеей {_mf:.1f} (n={len(_f)})"
          f" · НИКОГДА не тронутые {_mp:.1f} (n={len(_p)})")
    print("\n  ⇒ доживаемость падает с эксцентриситетом ⇒ периферия сажает мусорные личности")
    print("  ⇒ ровная ⇒ периферия не мешает, и резать нечего")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
