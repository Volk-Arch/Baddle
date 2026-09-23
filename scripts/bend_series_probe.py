"""bend_series_probe — ВЗЯТ ЛИ ИЗГИБ своей ногой: вход, сам угол и ВЫХОД, судимые ОТ ПУТИ УЧИТЕЛЯ (роадмап I · 54 · 56 · 53).

Сырьё — то, что пишет живой судья (`lived_judge_probe`): поза своей ноги `baddle_lived_pose_<pid>_own.csv` (время мира, x, y,
курс°) ⊕ след руля `baddle_lived_motor_substrate_<pid>.pkl` (боль, дуга рук, шея) во временной папке ⊕ путь учителя рядом со
связкой (`<связка>.teacher.npy`, x y на тик мира). Изгибы берутся с ПУТИ УЧИТЕЛЯ (отрезки его кривизны > 0.02 1/м длиной
≥ 10 м), а не с секунд ноги: прибор годится для любого изгиба любого маршрута. ⚠ «Метры от оси БЛИЖАЙШЕЙ полосы» (лог хоста)
смены полосы не видят — 09-21 тело после угла ехало по соседней, встречной, полосе «в 0.1 м от оси»; здесь судится
расстояние от пути учителя.

Бары на каждый изгиб, до которого нога дошла (пре-рег. 09-21): ① без боли от 3 с до входа до 5 с после выхода · ② курс за
это время повёрнут как у учителя (±15°) · ③ ВЫХОД ВЗЯТ: медиана расстояния от пути учителя за 5 с после выхода ≤ 1.5 м ·
④ тело шло (свой путь ≥ 0.8 пути учителя на том же отрезке). Рядом — без бара: ход на входе против хода учителя, подъезд,
шея на прямой и в углу. FAIL любого бара на любом изгибе — FAIL ноги.

    BS_BUNDLE=<связка учителя>.json [BS_POSE=<поза>.csv BS_TRACE=<след>.pkl] python scripts/bend_series_probe.py
Без BS_POSE / BS_TRACE берутся самые свежие во временной папке.
"""
import glob
import os
import pickle
import sys
import tempfile

import numpy as np

TICK_S = 0.05            # шаг мира живого судьи, с — путь учителя пишется на каждый тик
BEND_KAPPA = 0.02        # изгиб на пути учителя, 1/м (кольцо: 0.027; прямые ≤ 0.003)
BEND_MIN_M = 10.0
REACHED_M = 8.0          # нога дошла до изгиба: прошла в стольких метрах от его входа


def _newest(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(tempfile.gettempdir(), pattern)), key=os.path.getmtime)
    if not hits:
        raise SystemExit(f"нет сырья {pattern} во временной папке — сперва своя нога живого судьи")
    return hits[-1]


def _teacher_bends(xy: np.ndarray) -> tuple:
    """Путь учителя → (путь s, курс, кривизна, [(вход, выход) индексами])."""
    step = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(step)])
    base = 20                                                    # курс — по хорде в секунду пути: тик шумит
    head = np.unwrap(np.arctan2(xy[base:, 1] - xy[:-base, 1], xy[base:, 0] - xy[:-base, 0]))
    head = np.concatenate([np.full(base // 2, head[0]), head, np.full(base - base // 2, head[-1])])
    moving = np.gradient(s) > 1e-3
    kappa = np.where(moving, np.gradient(head) / np.maximum(np.gradient(s), 1e-6), 0.0)
    bends, i, n = [], 0, len(s)
    while i < n:
        if abs(kappa[i]) > BEND_KAPPA:
            j = i
            while j + 1 < n and abs(kappa[j + 1]) > 0.5 * BEND_KAPPA:
                j += 1
            if s[j] - s[i] >= BEND_MIN_M:
                bends.append((i, j))
            i = j + 1
        else:
            i += 1
    return s, head, kappa, bends


def main() -> int:
    bundle = os.environ.get("BS_BUNDLE")
    if not bundle or not os.path.exists(bundle + ".teacher.npy"):
        raise SystemExit("BS_BUNDLE=<связка учителя>.json — рядом с ней должен лежать путь учителя `.teacher.npy`")
    pose = os.environ.get("BS_POSE") or _newest("baddle_lived_pose_*_own.csv")
    trace = os.environ.get("BS_TRACE") or _newest("baddle_lived_motor_substrate_*.pkl")
    T = np.load(bundle + ".teacher.npy")[:, :2]
    ts, th, tk, bends = _teacher_bends(T)
    P = np.loadtxt(pose, delimiter=",", ndmin=2)
    t, x, y = P[:, 1], P[:, 2], P[:, 3]
    yaw = np.unwrap(np.radians(P[:, 4]))
    with open(trace, "rb") as fh:
        rows = pickle.load(fh)
    tt = np.array([r[0] for r in rows])
    pain = np.array([bool(r[7]) for r in rows])
    arc = np.array([r[4][0] for r in rows])
    neck = np.degrees(np.array([r[9][0] if len(r) > 9 and r[9][0] is not None else np.nan for r in rows], dtype=float))
    # расстояние своей позы от пути учителя и место на нём (индекс ближайшей точки пути учителя)
    #   путь учителя — несколько кругов: ближайшая точка ищется ВПЕРЁД от прошлой (окно 10 с его хода), иначе поза
    #   первого круга садится на тот же перекрёсток чужого круга
    near, j = np.zeros(len(x), dtype=int), 0
    for n, (a, b) in enumerate(zip(x, y)):
        hi = min(len(T), j + (600 if n == 0 else 200))
        j = j + int(np.argmin((T[j:hi, 0] - a) ** 2 + (T[j:hi, 1] - b) ** 2))
        near[n] = j
    off = np.hypot(T[near, 0] - x, T[near, 1] - y)
    own_s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    print(f"{os.path.basename(pose)} · {os.path.basename(trace)} · изгибов на пути учителя {len(bends)}")
    ok_all, judged = True, 0
    for k, (i0, i1) in enumerate(bends):
        at = np.flatnonzero(near >= i0)
        if at.size == 0 or off[at[0]] > REACHED_M:
            continue                                             # до этого изгиба нога не дошла
        out = np.flatnonzero(near >= i1)
        t_in = float(t[at[0]])
        t_out = float(t[out[0]]) if out.size else float("nan")
        if not t_out == t_out or t[-1] < t_out + 5.0:
            print(f"   изгиб {k + 1}: вход на {t_in:.1f} с — нога кончилась раньше 5 с после выхода, не судится")
            continue
        judged += 1
        span = (t >= t_in - 3.0) & (t <= t_out + 5.0)
        span_m = (tt >= t_in - 3.0) & (tt <= t_out + 5.0)
        hurt = int(pain[span_m].sum())
        turned = float(np.degrees(yaw[span][-1] - yaw[span][0]))
        j0, j1 = int(near[span][0]), int(near[span][-1])
        turned_t = float(np.degrees(th[j1] - th[j0]))
        after = (t > t_out) & (t <= t_out + 5.0)
        exit_off = float(np.median(off[after]))
        went = float(own_s[span][-1] - own_s[span][0]) / max(float(ts[j1] - ts[j0]), 1e-6)
        v_in = float((own_s[at[0]] - own_s[max(0, at[0] - 20)]) / max(t[at[0]] - t[max(0, at[0] - 20)], 1e-6))
        v_in_t = float((ts[i0] - ts[max(0, i0 - 20)]) / (20 * TICK_S))
        bars = (hurt == 0, abs(turned - turned_t) <= 15.0, exit_off <= 1.5, went >= 0.8)
        ok_all &= all(bars)
        corner = (tt >= t_in) & (tt <= t_out)
        print(f"   изгиб {k + 1} (у учителя {np.degrees(th[i1] - th[i0]):+.0f}° на {ts[i1] - ts[i0]:.0f} м, κ {np.median(tk[i0:i1]):+.3f}): "
              f"{'PASS' if all(bars) else 'FAIL'} — ① боль {hurt} · ② курс {turned:+.0f}° при {turned_t:+.0f}° у учителя · ③ ВЫХОД: от пути "
              f"учителя {exit_off:.1f} м (в самом углу {np.median(off[(t >= t_in) & (t <= t_out)]):.1f}, макс {off[span].max():.1f}) · ④ путь {went:.2f} пути учителя")
        print(f"      ход на входе {v_in:.1f} м/с при {v_in_t:.1f} у учителя · подъезд (3 с до входа) от пути учителя "
              f"{np.median(off[(t >= t_in - 3.0) & (t < t_in)]):.2f} м · шея в углу p50 {np.nanmedian(neck[corner]):+.1f}° · "
              f"дуга рук в углу p50 {np.median(arc[corner]):+.4f}")

        def pace(at_s):
            """Свой ход за секунду до `at_s`, м/с (путь позы)."""
            a, b = np.searchsorted(t, at_s - 1.0), min(np.searchsorted(t, at_s), len(t) - 1)
            return float((own_s[b] - own_s[a]) / max(t[b] - t[a], 1e-6))
        print(f"      ход (53, ступень ходом): за 3 с до входа {pace(t_in - 3.0):.1f} · на входе {pace(t_in):.1f} · на выходе "
              f"{pace(t_out):.1f} · через 3 с после выхода {pace(t_out + 3.0):.1f} м/с")
    if judged == 0:
        print("FAIL — нога не дошла ни до одного изгиба пути учителя (или кончилась раньше выхода)")
        return 1
    straight = (tt >= 3.0) & (tt <= float(t[np.flatnonzero(near >= bends[0][0])[0]]) - 3.0) if bends else np.zeros(tt.size, bool)
    if straight.any():
        flips = int(np.sum(np.diff(np.sign(arc[straight])) != 0))
        print(f"   прямая до первого изгиба: |шея| p90 {np.nanpercentile(np.abs(neck[straight]), 90):.1f}° · смен знака дуги рук "
              f"{flips} за {tt[straight][-1] - tt[straight][0]:.0f} с · от пути учителя p50 {np.median(off[(t >= 3.0) & (t <= tt[straight][-1])]):.2f} м")
    print(f"{'PASS' if ok_all else 'FAIL'} — изгибов судимо {judged}: вход, угол и выход от пути учителя")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
