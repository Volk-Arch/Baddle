"""ЗНАЕТ ЛИ ХОТЬ ОДНА ВЕЛИЧИНА ТРАКТА, ГДЕ КАНАЛ ВРЁТ — панель на ОДНИХ клетках.

⊘ ПРЕ-РЕГИСТРАЦИЯ: судится АБСОЛЮТНАЯ ошибка в единице канала `|Δq|` (не относительная — деление
на судимую величину превращает вопрос в «далеко ли»). Кандидат несёт бит, если AUC хвоста > 0.60.
⊙ Для сравнения печатается и ДАЛЬНОСТЬ как кандидат: если она бьёт всех, дело не в незнании.
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
Z_LO, Z_HI = 3.0, 40.0
COH = {}

def _auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    m = np.isfinite(s); s, p = s[m], p[m]
    if p.sum() < 20 or (~p).sum() < 20:
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    n1 = p.sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (~p).sum()))

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    _tri = _V.triangulate
    def tri(*a, **k):
        got = _tri(*a, **k)
        if got is not None:
            COH["coh"] = got[1].detach().cpu().numpy()
            COH["vouch"] = got[2].detach().cpu().numpy()
        return got
    _V.triangulate = tri

    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    cols, E, REL = {}, [], []
    for i in range(rec.n):
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        COH.clear()
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        if i < 8 or "coh" not in COH:
            continue
        vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None:
            continue
        law = fk.get("law") or {}; eh = float(law.get("eye_h", 1.5))
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        th_y = np.asarray(sc.th_y, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, np.asarray(sc.z).shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        off_floor = ~(np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf))
        if os.environ.get("WITH_FLOOR") == "1":
            off_floor = np.ones_like(off_floor)
        zh = np.asarray(sc.z, float) * eh
        e = np.abs(1.0 / zh - 1.0 / zt) * eh
        m = (off_floor & np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI)
             & np.isfinite(zh) & (zh > 0) & np.isfinite(e))
        if m.sum() < 200:
            continue
        cand = {
            "σ тракта (`_noise`)": getattr(sc, "_noise", None),
            "КОГЕРЕНТНОСТЬ (−coh)": -_V._sample_angles(COH["coh"], law, sc.th_y, sc.th_x),
            "ручательство (−vouch)": -_V._sample_angles(COH["vouch"], law, sc.th_y, sc.th_x),
            "вердикт |figure|": None if sc.figure is None else np.abs(np.asarray(sc.figure, float)),
            "σ вердикта `fig_sigma`": getattr(sc, "fig_sigma", None),
            "невязка куска `q_model_sigma`": getattr(sc, "q_model_sigma", None),
            "|q − приор куска|": (None if getattr(sc, "q_model", None) is None
                                  else np.abs(np.asarray(sc.q, float) - np.asarray(sc.q_model, float))),
            "ГРАНИЦА `edge`": getattr(sc, "edge", None),
            "непохожесть `unlike`": getattr(sc, "unlike", None),
            "⊙ ДАЛЬНОСТЬ (−q)": -np.asarray(sc.q, float),
            "⊙ эксцентриситет |θ|": np.abs(th_y) + np.abs(np.asarray(sc.th_x, float))[None, :],
        }
        for k, v in cand.items():
            if v is None or np.shape(v) != np.shape(zh):
                continue
            cols.setdefault(k, []).append(np.asarray(v, float)[m])
        E.append(e[m]); REL.append((e/np.maximum(np.abs(1.0/np.maximum(zt,1e-9)*eh),1e-12))[m])
        for k in list(cols):
            if len(cols[k]) != len(E):
                cols[k].append(np.full(int(m.sum()), np.nan))
    if not E:
        print("  ⊘ не набралось"); return 1
    e = np.concatenate(E); rel = np.concatenate(REL)
    tail = e > np.percentile(e, 75)
    tail_rel = rel > 0.20
    print(f"\n  {SET} · клеток {e.size} · ВНЕ ПОЛА · |Δq|: медиана {np.median(e):.5f} · "
          f"СКО {np.sqrt(np.mean(e**2)):.5f} · хвост = верхняя четверть")
    print(f"\n  {'кандидат (больше = хуже)':<34}{'corr':>9}{'AUC хвоста':>12}{'клеток':>10}")
    rows = []
    for k, v in cols.items():
        v = np.concatenate(v); mm = np.isfinite(v) & np.isfinite(e)
        if mm.sum() < 500:
            continue
        rows.append((abs(_auc(v[mm], tail[mm]) - 0.5), k,
                     _auc(v[mm], tail_rel[mm]), _auc(v[mm], tail[mm]), int(mm.sum())))
    for _, k, c, a, n in sorted(rows, reverse=True):
        mark = " ⭐" if abs(a - 0.5) > 0.10 else (" ⊗ ПЕРЕВЁРНУТ" if a < 0.45 else "")
        print(f"  {k:<34}{a:>10.3f}{c:>13.3f}{n:>10}{mark}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
