"""КАКАЯ σ НЕСЁТ БИТ — три кандидата на ОДНИХ клетках, против истины мира.

⊘ ПРЕ-РЕГИСТРАЦИЯ (до прогона):
   H0  нынешняя (ширина ЛЕПЕСТКА)         corr ≈ +0.03 · шкала ≈ 1.2   ← уже мерено
   H1  ширина СЫРОГО населения в лепестке  corr > 0.15 — если разногласие следа несёт бит
   H2  σ канала / √N следа                 corr > 0.15 — если бит несёт ЧИСЛО отсчётов
   H3  масса ВНЕ лепестка (соперник)       corr > 0.15 — если бит несёт вторая мода
⚠ Судится ВНЕ ПОЛА (там отвечает плоскость), 3-40 м, как `sigma_scale_probe`.
"""
from __future__ import annotations
import inspect as _insp, math, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
import process.retina_ops as _RO
from process.retina_ops import footprint_edges, rect_sums

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
Z_LO, Z_HI = 3.0, 40.0
STASH = {}

_orig = _RO.gather_angles
def spy(field, law, th_y, th_x, weight=None, prior=None, span=None, tune=None):
    got = _orig(field, law, th_y, th_x, weight=weight, prior=prior, span=span, tune=tune)
    if got is None or tune is None:
        return got
    # ⊙ пересобрать население ТЕМ ЖЕ кодом, что и орган, и снять с него другие ширины
    a = np.asarray(field, dtype=np.float32); h, w = a.shape[0], a.shape[1]
    ey, ex = footprint_edges(law, th_y, th_x, (h, w))
    ok = np.isfinite(a)
    wt = np.where(ok, 1.0 if weight is None else np.nan_to_num(np.asarray(weight, float)), 0.0)
    wt = (np.maximum(wt, 0.0) + 1e-12).astype(np.float32)
    pr = None if prior is None else np.nan_to_num(np.asarray(prior, dtype=float))
    if pr is not None:
        pr = np.broadcast_to(pr.reshape(-1, 1) if pr.ndim == 1 else pr, a.shape)
        a = a - pr
    ok = ok & np.isfinite(a)
    _s = np.asarray(weight, float) if weight is not None else None
    _sig = float(np.nanmedian(1.0 / np.sqrt(np.maximum(_s[np.isfinite(_s) & (_s > 0)], 1e-12))))
    step = max(_sig, 1e-9)
    tw = float(tune) / step
    nb = int(np.clip(round(2.0 * float(span) / step), 3, 4096))
    lo = 0.0 - 0.5 * nb * step
    idx = np.clip(np.floor((np.nan_to_num(a, nan=0.0) - lo) / step).astype(np.int64), 0, nb - 1)
    _ry = np.clip(np.searchsorted(ey[1:-1], np.arange(h), side="right"), 0, len(ey) - 2)
    _rx = np.clip(np.searchsorted(ex[1:-1], np.arange(w), side="right"), 0, len(ex) - 2)
    _lin = ((_ry[:, None] * (len(ex) - 1) + _rx[None, :]) * nb + idx).ravel()
    pop = np.bincount(_lin, weights=wt.ravel().astype(np.float64),
                      minlength=(len(ey) - 1) * (len(ex) - 1) * nb
                      ).reshape(len(ey) - 1, len(ex) - 1, nb).transpose(2, 0, 1)
    # ⊙ ЧИСЛО ОТСЧЁТОВ следа — невзвешенное население
    cnt = rect_sums(ok.astype(np.float32), ey, ex)
    act = pop.copy()
    if tw >= 1.0:
        act = np.zeros_like(pop)
        for _j in np.arange(-int(tw), int(tw) + 1):
            _wj = 0.5 * (1.0 + math.cos(math.pi * float(_j) / tw))
            if _wj <= 0.0:
                continue
            act[max(0, _j): nb - max(0, -_j)] += _wj * pop[max(0, -_j): nb - max(0, _j)]
    k = np.argmax(act, axis=0)
    _b = np.arange(nb, dtype=float)[:, None, None]
    lobe = (np.abs(_b - k[None].astype(float)) <= max(tw, 1.5))
    lw = np.maximum((act * lobe).sum(0), 1e-12)
    cen = (act * lobe * _b).sum(0) / lw
    # H1 · СЫРОЕ население в лепестке — второй момент БЕЗ свёртки настройкой
    pw = np.maximum((pop * lobe).sum(0), 1e-12)
    pcen = (pop * lobe * _b).sum(0) / pw
    var_raw = (pop * lobe * (_b - pcen[None]) ** 2).sum(0) / pw
    h1 = step * np.sqrt(np.maximum(var_raw, 0.0) + 1.0 / 12.0)
    # H2 · σ канала / √N
    h2 = step / np.sqrt(np.maximum(cnt, 1.0))
    # H3 · масса ВНЕ лепестка — доля соперника
    tot = np.maximum(pop.sum(0), 1e-12)
    h3 = 1.0 - pw / tot
    STASH["h0"] = np.asarray(got[1], float)
    STASH["h1"], STASH["h2"], STASH["h3"] = h1, h2, h3
    STASH["cnt"] = cnt
    return got
_RO.gather_angles = spy


def _auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    m = np.isfinite(s)
    s, p = s[m], p[m]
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
    _V.gather_angles = spy
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    keys = ("h0", "h1", "h2", "h3", "cnt")
    COL = {k: [] for k in keys}
    E = []
    for i in range(rec.n):
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        STASH.clear()
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        if i < 8 or "h0" not in STASH:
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
        zh = np.asarray(sc.z, float) * eh
        if np.shape(STASH["h0"]) != np.shape(zh):
            continue
        e = np.abs(1.0 / zh - 1.0 / zt) * eh
        m = (off_floor & np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI)
             & np.isfinite(zh) & (zh > 0) & np.isfinite(e))
        if m.sum() < 200:
            continue
        for k in keys:
            COL[k].append(np.asarray(STASH[k], float)[m])
        E.append(e[m])
    if not E:
        print("  ⊘ не набралось"); return 1
    e = np.concatenate(E)
    tail = e > np.percentile(e, 75)
    print(f"\n  {SET} · клеток {e.size} · прожитая |e|: медиана {np.median(e):.5f} · СКО {np.sqrt(np.mean(e**2)):.5f}")
    print(f"\n  {'кандидат':<34}{'медиана':>10}{'p95/p5':>9}{'corr':>9}{'AUC хвоста':>12}{'СКО|e|/σ':>10}")
    names = {"h0": "H0 ширина ЛЕПЕСТКА (нынешняя)", "h1": "H1 сырое население в лепестке",
             "h2": "H2 σ канала / √N следа", "h3": "H3 масса ВНЕ лепестка (доля)",
             "cnt": "⊙ N отсчётов следа (не σ)"}
    for k in keys:
        v = np.concatenate(COL[k]); mm = np.isfinite(v)
        if mm.sum() < 100:
            print(f"  {names[k]:<34} ⊘"); continue
        med = float(np.median(v[mm]))
        p5, p95 = np.percentile(v[mm], 5), np.percentile(v[mm], 95)
        c = float(np.corrcoef(v[mm], e[mm])[0, 1])
        a = _auc(v[mm], tail[mm])
        sc_ = float(np.sqrt(np.mean(e[mm] ** 2))) / max(med, 1e-12)
        print(f"  {names[k]:<34}{med:>10.5f}{p95/max(p5,1e-12):>9.2f}{c:>+9.3f}{a:>12.3f}"
              f"{(sc_ if k not in ('h3','cnt') else float('nan')):>10.2f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
