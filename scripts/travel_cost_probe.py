"""ЦЕНА ИЗ ХОДА ПРОТИВ ЦЕНЫ ИЗ СТЕРЕО — развилка «нужна ли полю дальность вообще».

## ВОПРОС

Цена поля проходимости сегодня — «насколько клетка ближе своего пола» — ТРЕБУЕТ биения двух глаз, а
биение мерено врущим: диспаритет читается в 0.86 от истинного (масштаб, не смещение). У зверя точной
дальности нет вовсе, и та же цена добывается ХОДОМ, куда дальность не входит:

    ЗЕМЛЯ под углом `вниз` лежит на z = 1/tan(вниз) высот глаза — ГЕОМЕТРИЯ, не измерение.
    Проехав T, я знаю, КУДА эта точка обязана была сместиться на кадре. Клетка, сместившаяся
    ИНАЧЕ, — не земля. Дальность в этом рассуждении не участвует ни разу.

Это вырожденный член нашего же примитива: «задержать ⊕ сравнить» с ПУСТЫМ семейством — предсказали
переносом, вычли, остаток и есть ответ (`docs/vision-laws.md` §1).

## КАК СНИМАЕТСЯ ХОД — фазой САМОГО глаза, а не вторым органом

`z(t)·conj(z(t−1))` поканально: `arg = −k·(δ·n̂)`, где `k = π/σ` клетки, `n̂` — направление несущей
её ориентации. Восемь ориентаций дают восемь уравнений на две неизвестные — апертурная задача
решается МНК, и решается В ЕДИНИЦАХ САМОЙ КЛЕТКИ: крупная клетка меряет большие сдвиги грубо,
мелкая — малые точно. Крупное-к-мелкому опять выходит из геометрии.

## ПРЕ-РЕГИСТРАЦИЯ, БАРОМ ЗАДОМ НАПЕРЁД

Цена ИЗ ХОДА обязана дать AUC не хуже **0.634** ПРИ БОЛЬШЕМ населении клеток (у стерео отвечают 27%,
у хода предела диспаритета нет).
  ⊗ хуже     ⇒ стерео остаётся, и тогда чинить масштаб 0.86, начиная с его зависимости от базы
  ✅ не хуже ⇒ стерео уходит из ездового тракта, и вопрос про 18% уходит вместе с ним

⚠ ЗАЖИМЫ ЗАМЕРА, названные вслух: взгляд держится ПРЯМО (иначе клетка меряет свой же поворот);
проезд `T` берётся у МИРА, а не у интегратора тела — здесь спрашивается, несёт ли остаток бит, а не
хорош ли собственный одометр. ⚠ Истина (семантика) ТОЛЬКО судит.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/travel_cost_probe.py [кадров]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                       # noqa: E402
from utils.determinism import pin                                        # noqa: E402
pin()
from adapters.eye import Eye, focal_px, ORIENTS                          # noqa: E402
from process.metadrive_world import MetaDriveWorld                       # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
DT = 0.06


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    a = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(a)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def flow_from_beat(z_now, z_prev, sigma_px):
    """СДВИГ КАЖДОЙ КЛЕТКИ В ЕЁ ПИКСЕЛЯХ — МНК по восьми ориентациям. → (dx, dy, вес)."""
    th = np.arange(ORIENTS) * np.pi / ORIENTS
    A = np.stack([np.cos(th), np.sin(th)], axis=1)                       # (O, 2)
    pinv = np.linalg.pinv(A)                                             # (2, O)
    b = z_now * np.conj(z_prev)
    ph = np.angle(b)                                                     # (R, S, O), завёрнута
    k = (np.pi / np.maximum(sigma_px, 1e-6))[:, None, None]              # своя несущая у кольца
    rhs = -ph / k                                                        # δ·n̂ в пикселях
    d = np.einsum("ij,rsj->rsi", pinv, rhs)                              # (R, S, 2)
    w = np.abs(b).sum(axis=2)                                            # согласие двух мигов
    return d[..., 0], d[..., 1], w


def main():
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    eye = Eye()
    trav, ster, lab_t, lab_s = [], [], [], []
    prev = None
    for _ in range(N):
        w.step(DT, steer=0.0, throttle=0.35)
        L, R = w.render(), w.render_right()
        law = w.depth_law()
        fov = float(law["fov_deg"])
        s = eye.look(eye.frames(L, R, fov_deg=fov), fov_deg=fov)
        H, W = L.shape[0], L.shape[1]
        f = focal_px(fov, W)
        ca, sa = np.cos(s.alpha), np.sin(s.alpha)
        thx = s.gaze[0] + np.asarray(s.ecc, float)[:, None] * ca[None, :]
        thy = s.gaze[1] + np.asarray(s.ecc, float)[:, None] * sa[None, :]
        thy_h = np.arctan((0.5 - float(law["horizon_frac"])) * H / f)
        thx_h = np.arctan((float(law["heading_frac"]) - 0.5) * W / f)
        down = thy_h - thy
        px = np.clip((W * 0.5 + f * np.tan(thx)).astype(int), 0, W - 1)
        py = np.clip((H * 0.5 - f * np.tan(thy)).astype(int), 0, H - 1)
        sem = np.asarray(w.semantic)[py, px]
        stands = ~np.isin(sem, (1, 2))
        eh = float(law["eye_h"])
        # ── ЦЕНА ИЗ СТЕРЕО (как в `cost_bit_probe`) ──
        d = np.asarray(s.disparity, float)
        ok_s = np.asarray(s.seen, bool) & np.isfinite(d) & (d >= 1.0) & (down > 0.01)
        if ok_s.any():
            z = (f * float(law["baseline"]) / np.maximum(d, 1e-9)) / eh
            ratio = z * np.tan(np.maximum(down, 1e-6))
            c = 1.0 - ratio / (np.median(ratio[ok_s]) or 1.0)
            ster.append(c[ok_s]); lab_s.append(stands[ok_s])
        # ── ЦЕНА ИЗ ХОДА ──
        if prev is not None and prev[0].shape == s.z.shape:
            dx, dy, wgt = flow_from_beat(s.z, prev[0], np.asarray(s.sigma_px, float))
            T = float(prev[1]) * DT / eh                                 # проезд в высотах глаза
            zg = 1.0 / np.tan(np.maximum(down, 1e-6))                     # ЗЕМЛЯ: чистая геометрия
            xg = zg * np.tan(thx - thx_h)
            zp = np.maximum(zg - T, 1e-3)
            thy2 = thy_h - np.arctan(1.0 / zp)
            thx2 = thx_h + np.arctan(xg / zp)
            gx = f * (np.tan(thx2) - np.tan(thx))
            gy = -f * (np.tan(thy2) - np.tan(thy))
            lam = 2.0 * np.asarray(s.sigma_px, float)[:, None]
            # ⊙ остаток В ЕДИНИЦАХ СВОЕЙ ДЛИНЫ ВОЛНЫ — там, где фаза однозначна
            resid = np.hypot(dx - gx, dy - gy) / np.maximum(lam, 1e-6)
            # ⚠⚠ ЧЕСТНОЕ НАСЕЛЕНИЕ ФАЗЫ — ТОТ ЖЕ ЗАКОН, ЧТО У ДИСПАРИТЕТА. Клетка однозначна лишь
            # внутри ПОЛУВОЛНЫ; земля у бампера летит на десятки пикселей за кадр, её фаза
            # заворачивается, и остаток становится шумом заворота. Первая редакция этого зажима не
            # ставила и напечатала AUC **0.2402** — НИЖЕ случайного, то есть ровно наизнанку:
            # у земли остаток был велик ПО ЗАВОРОТУ, у далёкого стоящего мал по малости хода.
            ok_t = (np.asarray(s.seen, bool) & (down > 0.01) & np.isfinite(resid)
                    & (np.hypot(gx, gy) < 0.5 * lam)          # предсказанный ход внутри полуволны
                    & (wgt > np.median(wgt)))
            if ok_t.any():
                trav.append(resid[ok_t]); lab_t.append(stands[ok_t])
        prev = (s.z.copy(), float(getattr(w, "speed", 0.0) or 0.0))
    t, lt = np.concatenate(trav), np.concatenate(lab_t)
    q, lq = np.concatenate(ster), np.concatenate(lab_s)
    print("=" * 78)
    print(f"ЦЕНА ИЗ ХОДА ПРОТИВ ЦЕНЫ ИЗ СТЕРЕО — {N} ездовых кадров")
    print(f"  {'вход':<26}{'клеток':>9}{'из них стоит':>14}{'AUC стоит/пол':>16}")
    print(f"  {'ХОД (остаток к земле)':<26}{len(t):>9}{int(lt.sum()):>14}{auc(t[lt], t[~lt]):>16.4f}")
    print(f"  {'СТЕРЕО (ближе своего пола)':<26}{len(q):>9}{int(lq.sum()):>14}{auc(q[lq], q[~lq]):>16.4f}")
    print("-" * 78)
    a_t, a_q = auc(t[lt], t[~lt]), auc(q[lq], q[~lq])
    print(f"  население: ход {len(t)} против стерео {len(q)}  ⇒  ×{len(t)/max(len(q),1):.2f}")
    if a_t >= a_q - 0.01 and len(t) >= len(q):
        v = "✅ ХОД НЕ ХУЖЕ ПРИ БОЛЬШЕМ НАСЕЛЕНИИ — стерео из ездового тракта уходит"
    elif a_t >= a_q - 0.01:
        v = "⊘ ХОД НЕ ХУЖЕ, НО НАСЕЛЕНИЕ МЕНЬШЕ — предъявленное условие не выполнено"
    else:
        v = "⊗ ХОД ХУЖЕ — стерео остаётся, и тогда чинить масштаб 0.86"
    print("  ВЕРДИКТ:", v)
    print("=" * 78)


if __name__ == "__main__":
    main()
