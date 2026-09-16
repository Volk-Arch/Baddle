"""road_lead_probe — ЧТО В СТОЯЧЕМ ПОЛЕ ОПЕРЕЖАЕТ РУЛЬ (роадмап 6, замер до стройки; 09-13 вечер).

Руль сегодня — блуждание Орнштейна-Уленбека без единого чтения зрения; все прежние формы «куда ехать» (поле проходимости,
эйконал, туман, прайор маршрута) сняты замером. Прежде чем строить руль по зрению, спрашиваем у записи живого мира
(`carla_live20`: автопилот кругом квартала, руль в позе `steer`), какое ЧТЕНИЕ стоячего поля ОПЕРЕЖАЕТ поворот руля —
предсказание должно ВЕСТИ (`docs/principles.md`, «Чем предсказание отличается от его имитации»), а не судить задним числом.

Кандидаты — только то, что орган и так считает на каждом шаге мира (`InnerEye.step`), по клеткам сетчатки (кольца × спицы):
  Δнеобъясн  — необъяснённое слева минус справа (`_mu0`): дорога открывается там, где поле не ждало
  Δход       — радиальный ход слева минус справа (`_d0`): внешняя сторона поворота течёт быстрее
  центр-необ — азимутальный центроид необъяснённого (Σ μ·cos α / Σ μ)
  центр-энерг— азимутальный центроид остатка вида (`_E0`)
  низ-Δнеобъ — то же необъяснённое, но по нижним кольцам (полотно), слева минус справа
Истина — руль автопилота `steer(t+τ)` и скорость курса позы `yaw_rate(t+τ)` на τ = 0…3 с.

⊗ Первая редакция (09-13) судила голой корреляцией ρ(чтение(t), руль(t+τ)) с суррогатом «руль, сдвинутый на полкруга»:
  ρ вышли 0.5…0.8 — и такие же у суррогата (0.54 · 0.63): автопилот ездит кругом, полкруга сдвига кладёт поворот на
  поворот другого круга, и суррогат нулём не был. И сама голая ρ читает не опережение, а СОПРОВОЖДЕНИЕ: чтение поля идёт
  с текущим поворотом (пик при τ = 0: 0.80 у полотна), а руль автокоррелирован — ρ на τ > 0 есть эхо настоящего.
  ⇒ Опережение есть то, что чтение знает о руле ЧЕРЕЗ τ СВЕРХ того, что о нём знает НАСТОЯЩИЙ поворот: прибавка R²
  регрессии steer(t+τ) ~ [чтение(t), steer(t), yaw_rate(t)] против [steer(t), yaw_rate(t)]; нуль — та же прибавка от
  суррогата чтения с перемешанными фазами Фурье (та же автокорреляция, порядок событий стёрт), максимум по 20 суррогатам.

⚠ ПРЕ-РЕГИСТРАЦИЯ: есть кандидат с прибавкой R² ≥ 0.05 при τ ≥ 0.5 с, выше нуля суррогатов, → руль (6) строится
оседанием на этом чтении, 10 · 11 остаются припаркованными; нет ни одного → зрение дороги не даёт, 10 · 11 (контуры)
снимаются с парковки как предусловие 6. Сырые чтения и цели пишутся в %TEMP% (`baddle_road_lead_<запись>.npz`) —
переигровка анализа без прогона кадров.

usage: RT_SET=carla_live20 [N_FRAMES=…] [RL_REPLAY=1] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/road_lead_probe.py
"""
import os
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils.recording import POSE_COLS, open_set  # noqa: E402

LAGS_S = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
N_SURR = 20


def _readouts(ie) -> dict:
    """Чтения стоячего поля после шага мира — по клеткам (кольца × спицы), в системе головы."""
    mu = None if ie._mu0 is None else np.asarray(ie._mu0, dtype=float)
    d0 = None if ie._d0 is None else np.asarray(ie._d0, dtype=float)
    E = None if ie._E0 is None else np.abs(np.asarray(ie._E0)).sum(axis=2)
    ca = np.cos(np.asarray(ie._alpha, dtype=float))[None, :]        # +1 вправо, −1 влево (спицы)
    left, right = ca < -0.3, ca > 0.3
    out = {}
    if mu is not None:
        out["Δнеобъясн"] = float(mu[np.broadcast_to(left, mu.shape)].mean() - mu[np.broadcast_to(right, mu.shape)].mean())
        w = mu.sum()
        out["центр-необ"] = float((mu * ca).sum() / w) if w > 1e-9 else 0.0
        low = mu[mu.shape[0] * 2 // 3:]                                    # нижняя треть колец — полотно
        cl = np.broadcast_to(ca, low.shape)
        out["низ-Δнеобъ"] = float(low[cl < -0.3].mean() - low[cl > 0.3].mean())
    if d0 is not None:
        out["Δход"] = float(d0[np.broadcast_to(left, d0.shape)].mean() - d0[np.broadcast_to(right, d0.shape)].mean())
    if E is not None:
        w = E.sum()
        out["центр-энерг"] = float((E * ca).sum() / w) if w > 1e-9 else 0.0
    return out


def _r2(y: np.ndarray, X: np.ndarray) -> float:
    """R² линейной регрессии y ~ X (со свободным членом), по конечным строкам."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 60:
        return float("nan")
    Xa = np.column_stack([np.ones(int(m.sum())), X[m]])
    beta, *_ = np.linalg.lstsq(Xa, y[m], rcond=None)
    res = y[m] - Xa @ beta
    tot = float(((y[m] - y[m].mean()) ** 2).sum())
    return float(1.0 - (res ** 2).sum() / tot) if tot > 1e-12 else float("nan")


def _phase_surrogate(x: np.ndarray, rng) -> np.ndarray:
    """Суррогат с перемешанными фазами Фурье: та же автокорреляция, порядок событий стёрт."""
    x = np.asarray(x, dtype=float)
    m = np.isfinite(x)
    y = np.where(m, x, np.nanmean(x))
    f = np.fft.rfft(y - y.mean())
    ph = rng.uniform(0, 2 * np.pi, f.size)
    ph[0] = 0.0
    if f.size % 2 == 0 and y.size % 2 == 0:
        ph[-1] = 0.0
    s = np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=y.size) + y.mean()
    return s


def _gain(x: np.ndarray, target: np.ndarray, steer: np.ndarray, yaw: np.ndarray, lag: int) -> float:
    """Прибавка R²: сколько чтение(t) знает о цели(t+τ) сверх настоящего поворота [steer(t), yaw(t)]."""
    n = target.size - lag
    y = target[lag:lag + n]
    base = np.column_stack([steer[:n], yaw[:n]])
    r0 = _r2(y, base)
    r1 = _r2(y, np.column_stack([x[:n], base]))
    return float(r1 - r0)


def analyse(rows: dict, steer: np.ndarray, yaw_rate: np.ndarray, dt: float) -> int:
    rng = np.random.default_rng(23)
    n = steer.size
    print(f"\nОПЕРЕЖАЕТ ЛИ ЧТЕНИЕ ПОЛЯ РУЛЬ — прибавка R² к настоящему повороту, по τ; нуль = максимум по {N_SURR} суррогатам")
    leads = []
    for target_name, target in (("steer", steer), ("yaw_rate", yaw_rate)):
        print(f"\n  цель: {target_name}   " + "  ".join(f"τ={s:.2f}".rjust(8) for s in LAGS_S) + "   нуль(τ≥0.5)   ρ(τ=0)")
        for k, x in rows.items():
            gains = [_gain(x, target, steer, yaw_rate, int(round(s / dt))) for s in LAGS_S]
            null = float(np.nanmax([np.nanmax([_gain(_phase_surrogate(x, rng), target, steer, yaw_rate, int(round(s / dt)))
                                               for s in LAGS_S if s >= 0.5]) for _ in range(N_SURR)]))
            m = np.isfinite(x) & np.isfinite(target)
            rho0 = float(np.corrcoef(x[m], target[m])[0, 1]) if m.sum() > 30 else float("nan")
            print(f"  {k:<12}" + "  ".join(f"{g:+.3f}".rjust(8) for g in gains) + f"   {null:+.3f}      {rho0:+.3f}")
            for s, g in zip(LAGS_S, gains):
                if s >= 0.5 and np.isfinite(g) and g >= 0.05 and g > null:
                    leads.append((target_name, k, s, g, null))
    print("\nВЕРДИКТ (бар пре-регистрации: прибавка R² ≥ 0.05 при τ ≥ 0.5 с и выше нуля суррогатов):")
    for t, k, s, g, null in leads:
        print(f"   ✓ {k} знает о {t} через {s:.2f} с сверх настоящего поворота: +{g:.3f} (нуль {null:+.3f})")
    if not leads:
        print("   ✗ ни одно чтение поля не опережает руль сверх настоящего поворота — зрение дороги не даёт:"
              " 10 · 11 (контуры) снимаются с парковки как предусловие 6")
    return 0 if leads else 1


def main() -> int:
    rec = open_set()
    if rec is None or rec.poses is None:
        print(f"  [SKIP] no recording with poses in media/{os.environ['RT_SET']}")
        return 1
    raw = os.path.join(tempfile.gettempdir(), f"baddle_road_lead_{rec.name}.npz")
    if os.environ.get("RL_REPLAY") and os.path.exists(raw):
        d = np.load(raw, allow_pickle=True)
        rows = {str(k): d["rows"].item()[k] for k in d["rows"].item()}
        print(f"переигровка анализа по {raw}")
        return analyse(rows, d["steer"], d["yaw_rate"], float(d["dt"]))
    n = int(os.environ.get("N_FRAMES", rec.n))
    n = min(n, rec.n)
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    dt = float(rec.dt)
    i_steer, i_yaw = POSE_COLS.index("steer"), POSE_COLS.index("yaw_rate")
    steer = rec.poses[:n, i_steer].astype(float)
    yaw_rate = rec.poses[:n, i_yaw].astype(float)
    rows: dict = {}
    print(f"{rec.name}: {n} frames · step {dt:.4f} s · автопилот рулит (steer в позе)", flush=True)
    t0 = time.time()
    for i in range(n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=dt, parvo=True)
        r = _readouts(rt.vision.field())
        for k, v in r.items():
            rows.setdefault(k, np.full(n, np.nan))[i] = v
        if i % 400 == 0:
            print(f"  frame {i}/{n} · {time.time() - t0:.0f} s", flush=True)
    np.savez(raw, rows=np.array(rows, dtype=object), steer=steer, yaw_rate=yaw_rate, dt=dt)
    print(f"сырьё: {raw}")
    return analyse(rows, steer, yaw_rate, dt)


if __name__ == "__main__":
    sys.exit(main())
